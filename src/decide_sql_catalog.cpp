#include "decide_sql_catalog.hpp"

#include "anofox_function_alias.hpp"
#include "decide_function_docs.hpp"
#include "decide_guard.hpp"
#include "decide_interrupt.hpp"
#include "decide_source.hpp"
#include "duckdb_compat.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/schema_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/view_catalog_entry.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/parser/constraints/check_constraint.hpp"
#include "duckdb/parser/constraints/foreign_key_constraint.hpp"
#include "duckdb/parser/constraints/not_null_constraint.hpp"
#include "duckdb/parser/constraints/unique_constraint.hpp"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <set>
#include <sstream>
#include <unordered_set>

namespace duckdb {
namespace anofox {

namespace {

string QuoteIdent(const string &ident) {
	return "\"" + StringUtil::Replace(ident, "\"", "\"\"") + "\"";
}

string QuoteSqlStringLiteral(const string &val) {
	string out = "'";
	for (char c : val) {
		if (c == '\'') {
			out += "''";
		} else {
			out.push_back(c);
		}
	}
	out.push_back('\'');
	return out;
}

string SanitizeSlotIdentifier(const string &name) {
	string out;
	out.reserve(name.size());
	for (char c : name) {
		unsigned char uc = static_cast<unsigned char>(c);
		if (std::isalnum(uc) || c == '_') {
			out.push_back(static_cast<char>(std::tolower(uc)));
		} else {
			out.push_back('_');
		}
	}
	if (out.empty() || std::isdigit(static_cast<unsigned char>(out[0]))) {
		out = "col_" + out;
	}
	return out;
}

string CategorizeType(const LogicalType &type) {
	if (type.id() == LogicalTypeId::BOOLEAN) {
		return "boolean";
	}
	if (type.IsNumeric()) {
		return "numeric";
	}
	if (type.IsTemporal()) {
		return "temporal";
	}
	if (type.id() == LogicalTypeId::VARCHAR || type.id() == LogicalTypeId::CHAR ||
	    type.id() == LogicalTypeId::ENUM) {
		return "string";
	}
	return "other";
}

string BuildQualifiedSql(const string &catalog, const string &schema, const string &name) {
	if (!catalog.empty() && !schema.empty()) {
		return QuoteIdent(catalog) + "." + QuoteIdent(schema) + "." + QuoteIdent(name);
	}
	if (!schema.empty()) {
		return QuoteIdent(schema) + "." + QuoteIdent(name);
	}
	return QuoteIdent(name);
}

string BuildDisplayName(const string &catalog, const string &schema, const string &name,
                        const string &default_catalog) {
	const bool is_default_cat = catalog.empty() || StringUtil::CIEquals(catalog, default_catalog);
	const bool is_main_schema = schema.empty() || StringUtil::CIEquals(schema, "main");
	if (is_default_cat && is_main_schema) {
		return name;
	}
	if (is_default_cat) {
		return schema + "." + name;
	}
	if (is_main_schema) {
		return catalog + "." + name;
	}
	return catalog + "." + schema + "." + name;
}

bool MatchesScopeTables(const DecideSqlRelation &rel, const vector<string> &tables) {
	if (tables.empty()) {
		return true;
	}
	const string sch_tbl = rel.schema.empty() ? rel.name : (rel.schema + "." + rel.name);
	const string cat_tbl = rel.catalog.empty() ? rel.name : (rel.catalog + "." + rel.name);
	const string full_tbl =
	    (rel.catalog.empty() || rel.schema.empty()) ? rel.name : (rel.catalog + "." + rel.schema + "." + rel.name);

	for (const auto &target : tables) {
		if (StringUtil::CIEquals(target, rel.name) || StringUtil::CIEquals(target, sch_tbl) ||
		    StringUtil::CIEquals(target, cat_tbl) || StringUtil::CIEquals(target, full_tbl) ||
		    StringUtil::CIEquals(target, rel.display_name) || StringUtil::CIEquals(target, rel.qualified_sql)) {
			return true;
		}
	}
	return false;
}

bool ContainsCaseInsensitive(const vector<string> &haystack, const string &needle) {
	for (const auto &item : haystack) {
		if (StringUtil::CIEquals(item, needle)) {
			return true;
		}
	}
	return false;
}

void AppendUniqueFk(vector<DecideSqlForeignKey> &fks, const DecideSqlForeignKey &edge) {
	for (const auto &existing : fks) {
		if (StringUtil::CIEquals(existing.from_relation, edge.from_relation) &&
		    StringUtil::CIEquals(existing.to_relation, edge.to_relation) &&
		    existing.from_columns == edge.from_columns && existing.to_columns == edge.to_columns) {
			return;
		}
	}
	fks.push_back(edge);
}

bool IsForeignKeyColumn(const DecideSqlRelation &rel, const string &col_name) {
	for (const auto &fk : rel.foreign_keys) {
		if (!StringUtil::CIEquals(fk.from_relation, rel.qualified_sql)) {
			continue;
		}
		for (const auto &fc : fk.from_columns) {
			if (StringUtil::CIEquals(fc, col_name)) {
				return true;
			}
		}
	}
	return false;
}

bool IsIdLikeColumn(const string &col_name) {
	const string lower = StringUtil::Lower(col_name);
	if (lower == "id" || lower == "uuid" || lower == "guid" || StringUtil::EndsWith(lower, "_id")) {
		return true;
	}
	// Detect camelCase / PascalCase *ID or *Id (e.g. VendorID, RatecodeID, PULocationID, userId)
	// only when immediately preceded by a lowercase letter, digit, or underscore, avoiding English words
	// like "paid", "valid", "solid", "FinancialAid", "LegalAid".
	if (col_name.size() >= 3 && (StringUtil::EndsWith(col_name, "ID") || StringUtil::EndsWith(col_name, "Id"))) {
		unsigned char prev = static_cast<unsigned char>(col_name[col_name.size() - 3]);
		if (std::islower(prev) || std::isdigit(prev) || prev == '_') {
			return true;
		}
	}
	return false;
}

vector<string> SplitCatalogIdentTokens(const string &ident) {
	vector<string> toks;
	string cur;
	auto flush = [&]() {
		if (!cur.empty()) {
			toks.push_back(std::move(cur));
			cur.clear();
		}
	};
	for (size_t i = 0; i < ident.size(); ++i) {
		unsigned char uc = static_cast<unsigned char>(ident[i]);
		if (ident[i] == '_' || ident[i] == '-' || ident[i] == ' ') {
			flush();
			continue;
		}
		if (i > 0 && std::isupper(uc)) {
			unsigned char prev = static_cast<unsigned char>(ident[i - 1]);
			bool prev_lower = std::islower(prev) != 0;
			bool next_lower = (i + 1 < ident.size() && std::islower(static_cast<unsigned char>(ident[i + 1])) != 0);
			if (prev_lower || (std::isupper(prev) && next_lower)) {
				flush();
			}
		}
		cur.push_back(static_cast<char>(std::tolower(uc)));
	}
	flush();
	return toks;
}

bool IsIntegerTypeName(const string &type_name) {
	const string upper = StringUtil::Upper(type_name);
	return upper == "TINYINT" || upper == "SMALLINT" || upper == "INTEGER" || upper == "BIGINT" ||
	       upper == "HUGEINT" || upper == "UTINYINT" || upper == "USMALLINT" || upper == "UINTEGER" ||
	       upper == "UBIGINT" || upper == "UHUGEINT" || upper == "INT" || upper == "INT1" || upper == "INT2" ||
	       upper == "INT4" || upper == "INT8";
}

bool IsCategoricalNumericColumn(const DecideSqlRelation &rel, const DecideSqlColumn &col) {
	if (col.category != "numeric" || !IsIntegerTypeName(col.type_name)) {
		return false;
	}
	if (col.is_pk || IsForeignKeyColumn(rel, col.name) || IsIdLikeColumn(col.name)) {
		return true;
	}
	// Whole-token matching only (avoids false positives on measures like heart_rate, hourly_rate,
	// payment_cents, stock_level, moderated_count).
	static const std::unordered_set<string> kCatTokens = {
	    "type", "code", "flag", "status", "category", "zone", "region", "country", "vendor", "location", "tier",
	    "channel", "kind"};
	for (const auto &tok : SplitCatalogIdentTokens(col.name)) {
		if (kCatTokens.count(tok)) {
			return true;
		}
	}
	return false;
}

bool IsProseStringColumn(const DecideSqlColumn &col) {
	if (col.category != "string") {
		return false;
	}
	const string lower = StringUtil::Lower(col.name);
	static const char *const kProseExact[] = {"text", "description", "body", "message", "notes", "comment", "content",
	                                          "summary"};
	for (const char *w : kProseExact) {
		if (lower == w) {
			return true;
		}
	}
	static const char *const kProseSuffix[] = {"_text",  "_description", "_body",    "_message",
	                                           "_notes", "_comment",     "_content", "_summary"};
	for (const char *suf : kProseSuffix) {
		if (StringUtil::EndsWith(lower, suf)) {
			return true;
		}
	}
	if (col.has_long_values) {
		return true;
	}
	if (!col.sample_values.empty()) {
		size_t total_len = 0;
		for (const auto &sv : col.sample_values) {
			total_len += sv.size();
			if (sv.size() > 64 && sv.find(' ') != string::npos) {
				return true;
			}
		}
		if (total_len / col.sample_values.size() > 40) {
			return true;
		}
	}
	return false;
}

bool IsCategoricalStringColumn(const DecideSqlRelation &rel, const DecideSqlColumn &col) {
	return col.category == "string" && !col.is_pk && !IsForeignKeyColumn(rel, col.name) && !IsIdLikeColumn(col.name) &&
	       !IsProseStringColumn(col);
}

string MakeUniqueSlotName(const string &base_name, std::unordered_set<string> &used_names) {
	string candidate = SanitizeSlotIdentifier(base_name);
	if (used_names.insert(candidate).second) {
		return candidate;
	}
	for (idx_t idx = 2;; ++idx) {
		string numbered = candidate + "_" + std::to_string(idx);
		if (used_names.insert(numbered).second) {
			return numbered;
		}
	}
}

string BuildStringFilterPredicate(const string &alias, const DecideSqlColumn &col,
                                  std::unordered_set<string> &used_slot_names) {
	const string slot_name = MakeUniqueSlotName(col.name, used_slot_names);
	const vector<string> &hints = !col.sample_values.empty() ? col.sample_values : col.enum_values;
	if (!hints.empty()) {
		std::ostringstream pred;
		pred << alias << "." << QuoteIdent(col.name) << " = ?filter_" << slot_name << "[";
		for (size_t s = 0; s < hints.size(); ++s) {
			if (s > 0) {
				pred << ", ";
			}
			pred << QuoteSqlStringLiteral(hints[s]);
		}
		pred << "]";
		return pred.str();
	}
	return alias + "." + QuoteIdent(col.name) + " = ?filter_" + slot_name + ":TEXT";
}

template <class ENUM_TYPE = EnumType>
auto ExtractEnumValuesImpl(const LogicalType &type, int)
    -> decltype(ENUM_TYPE::GetValuesInsertOrder(type), ENUM_TYPE::GetSize(type), vector<string>()) {
	vector<string> out;
	if (type.id() != LogicalTypeId::ENUM) {
		return out;
	}
	const Vector &vals = ENUM_TYPE::GetValuesInsertOrder(type);
	const idx_t sz = ENUM_TYPE::GetSize(type);
	out.reserve(sz);
	for (idx_t i = 0; i < sz; ++i) {
		out.push_back(vals.GetValue(i).ToString());
	}
	return out;
}

template <class ENUM_TYPE = EnumType>
vector<string> ExtractEnumValuesImpl(const LogicalType &, long) {
	return {};
}

vector<string> ExtractEnumValues(const LogicalType &type) {
	return ExtractEnumValuesImpl(type, 0);
}

template <class ENTRY>
auto ExtractEntryTagsImpl(const ENTRY &entry, int)
    -> decltype((entry.tags), unordered_map<string, string>()) {
	unordered_map<string, string> out;
	for (const auto &kv : entry.tags) {
		out[::duckdb_compat::Str(kv.first)] = ::duckdb_compat::Str(kv.second);
	}
	return out;
}

template <class ENTRY>
unordered_map<string, string> ExtractEntryTagsImpl(const ENTRY &, long) {
	return {};
}

unordered_map<string, string> ExtractEntryTags(const CatalogEntry &entry) {
	return ExtractEntryTagsImpl(entry, 0);
}

string FormatForeignKeyEdge(const DecideSqlForeignKey &fk) {
	std::ostringstream os;
	os << fk.from_relation << "(";
	for (size_t c = 0; c < fk.from_columns.size(); ++c) {
		if (c > 0) {
			os << ", ";
		}
		os << fk.from_columns[c];
	}
	os << ") -> " << fk.to_relation << "(";
	for (size_t c = 0; c < fk.to_columns.size(); ++c) {
		if (c > 0) {
			os << ", ";
		}
		os << fk.to_columns[c];
	}
	os << ")";
	return os.str();
}

bool FindJoinCondition(const DecideSqlRelation &primary, const DecideSqlRelation &neighbor,
                       vector<std::pair<string, string>> &on_pairs) {
	on_pairs.clear();
	auto check_edges = [&](const vector<DecideSqlForeignKey> &edges) -> bool {
		for (const auto &fk : edges) {
			const bool forward = StringUtil::CIEquals(fk.from_relation, primary.qualified_sql) &&
			                     StringUtil::CIEquals(fk.to_relation, neighbor.qualified_sql);
			const bool reverse = StringUtil::CIEquals(fk.from_relation, neighbor.qualified_sql) &&
			                     StringUtil::CIEquals(fk.to_relation, primary.qualified_sql);
			if (!forward && !reverse) {
				continue;
			}
			const auto n = std::min(fk.from_columns.size(), fk.to_columns.size());
			for (size_t i = 0; i < n; ++i) {
				if (forward) {
					on_pairs.emplace_back(fk.from_columns[i], fk.to_columns[i]);
				} else {
					on_pairs.emplace_back(fk.to_columns[i], fk.from_columns[i]);
				}
			}
			if (!on_pairs.empty()) {
				return true;
			}
		}
		return false;
	};
	return check_edges(primary.foreign_keys) || check_edges(neighbor.foreign_keys);
}

} // namespace

string DecideSqlRelation::OptionDescription() const {
	std::ostringstream os;
	os << (display_name.empty() ? qualified_sql : display_name);
	if (is_view) {
		os << " (view)";
	}
	if (!comment.empty()) {
		os << " - " << comment;
	}
	if (!columns.empty()) {
		os << " | columns: ";
		for (size_t i = 0; i < columns.size(); ++i) {
			if (i > 0) {
				os << ", ";
			}
			const auto &col = columns[i];
			os << col.name << " (" << col.type_name;
			if (col.is_pk) {
				os << ", pk";
			}
			if (!col.comment.empty()) {
				os << ", \"" << col.comment << "\"";
			}
			if (!col.sample_values.empty()) {
				os << ", samples: ";
				const size_t n = std::min<size_t>(col.sample_values.size(), 5);
				for (size_t j = 0; j < n; ++j) {
					if (j > 0) {
						os << "/";
					}
					os << col.sample_values[j];
				}
			}
			os << ")";
		}
	}
	if (!foreign_keys.empty()) {
		os << " | fks: ";
		for (size_t i = 0; i < foreign_keys.size(); ++i) {
			if (i > 0) {
				os << ", ";
			}
			const auto &fk = foreign_keys[i];
			os << fk.from_relation << "(";
			for (size_t c = 0; c < fk.from_columns.size(); ++c) {
				if (c > 0) {
					os << ",";
				}
				os << fk.from_columns[c];
			}
			os << ") -> " << fk.to_relation << "(";
			for (size_t c = 0; c < fk.to_columns.size(); ++c) {
				if (c > 0) {
					os << ",";
				}
				os << fk.to_columns[c];
			}
			os << ")";
		}
	}
	return os.str();
}

namespace {

//! Longest sample that may be offered as a filter literal, in bytes. Samples are
//! read one character past it, so a value cut by left() is always over the limit
//! and can never be mistaken for a complete one.
constexpr idx_t MAX_SAMPLE_BYTES = 256;
constexpr idx_t SAMPLE_SCAN_ROWS = 4096;

string SampleProjection(const DecideSqlColumn &col) {
	return "left(CAST(" + QuoteIdent(col.name) + " AS VARCHAR), " + std::to_string(MAX_SAMPLE_BYTES + 1) + ")";
}

//! Reads the sample rows for `cols` in one scan of `rel` and stores the first
//! `limit` distinct values per column in byte order. False when the query failed.
bool SampleColumns(DecideReadSession &session, const DecideSqlRelation &rel, const vector<DecideSqlColumn *> &cols,
                   idx_t limit) {
	string projection;
	for (const auto *col : cols) {
		if (!projection.empty()) {
			projection += ", ";
		}
		projection += SampleProjection(*col);
	}
	auto res = session.Query("SELECT " + projection + " FROM " + rel.qualified_sql + " LIMIT " +
	                         std::to_string(SAMPLE_SCAN_ROWS));
	if (!res || res->HasError()) {
		return false;
	}
	vector<std::set<string>> distinct(cols.size());
	vector<bool> has_long(cols.size(), false);
	while (auto chunk = res->Fetch()) {
		if (chunk->size() == 0) {
			break;
		}
		for (idx_t c = 0; c < cols.size(); ++c) {
			for (idx_t r = 0; r < chunk->size(); ++r) {
				const Value v = chunk->GetValue(c, r);
				if (v.IsNull()) {
					continue;
				}
				const string &text = StringValue::Get(v);
				if (text.size() > MAX_SAMPLE_BYTES) {
					has_long[c] = true;
					continue;
				}
				distinct[c].insert(text);
				if (distinct[c].size() > limit) {
					distinct[c].erase(std::prev(distinct[c].end()));
				}
			}
		}
	}
	for (idx_t c = 0; c < cols.size(); ++c) {
		cols[c]->sample_values.assign(distinct[c].begin(), distinct[c].end());
		cols[c]->has_long_values = has_long[c];
	}
	return true;
}

} // namespace

void DecidePopulateSampleValues(ClientContext &context, DecideSqlRelation &rel, idx_t limit) {
	if (limit == 0 || !context.db || rel.qualified_sql.empty()) {
		return;
	}
	if (DecideInterrupted(context)) {
		throw InterruptException();
	}
	vector<DecideSqlColumn *> cols;
	for (auto &col : rel.columns) {
		if (col.category == "string") {
			cols.push_back(&col);
		}
	}
	if (cols.empty()) {
		return;
	}
	// Sampling is best-effort: a relation that cannot be read is left without
	// samples. Only an interrupt of the calling query gets out of here.
	try {
		DecideReadSession session(context);
		if (SampleColumns(session, rel, cols, limit) || cols.size() == 1) {
			return;
		}
		// One bad column (a generated column that errors, say) fails the whole
		// projection; give the others their samples one at a time.
		for (auto *col : cols) {
			SampleColumns(session, rel, {col}, limit);
		}
	} catch (InterruptException &) {
		throw;
	} catch (...) {
	}
}

namespace {

string DefaultCatalogName(ClientContext &context) {
	try {
		return ::duckdb_compat::Str(Catalog::GetCatalog(context, INVALID_CATALOG).GetName());
	} catch (...) {
		return "memory";
	}
}

//! Everything about a table/view entry that is available without binding it.
DecideSqlRelation DescribeEntryHeader(CatalogEntry &entry, SchemaCatalogEntry &schema, const string &default_catalog) {
	const string cat_name = ::duckdb_compat::Str(schema.catalog.GetName());
	const string sch_name = ::duckdb_compat::Str(schema.name);
	const string entry_name = ::duckdb_compat::Str(entry.name);
	DecideSqlRelation rel;
	rel.catalog = cat_name;
	rel.schema = sch_name;
	rel.name = entry_name;
	rel.qualified_sql = BuildQualifiedSql(cat_name, sch_name, entry_name);
	rel.display_name = BuildDisplayName(cat_name, sch_name, entry_name, default_catalog);
	rel.is_view = (entry.type == CatalogType::VIEW_ENTRY);
	if (!entry.comment.IsNull()) {
		rel.comment = entry.comment.ToString();
	}
	if (!schema.comment.IsNull()) {
		rel.schema_comment = schema.comment.ToString();
	}
	rel.tags = ExtractEntryTags(entry);
	return rel;
}

//! Columns and constraints. Binds the view when `entry` is one, so it can throw.
void DescribeEntryColumns(ClientContext &context, CatalogEntry &entry, DecideSqlRelation &rel) {
	const string &cat_name = rel.catalog;
	const string &sch_name = rel.schema;
	if (entry.type == CatalogType::TABLE_ENTRY) {
		auto &table = entry.Cast<TableCatalogEntry>();
		vector<string> pk_cols;
		vector<string> unique_cols;
		vector<string> not_null_cols;

		for (const auto &constraint : table.GetConstraints()) {
			if (!constraint) {
				continue;
			}
			if (constraint->type == ConstraintType::NOT_NULL) {
				auto &nn = constraint->Cast<NotNullConstraint>();
				not_null_cols.push_back(::duckdb_compat::Str(table.GetColumn(nn.index).GetName()));
			} else if (constraint->type == ConstraintType::UNIQUE) {
				auto &unique = constraint->Cast<UniqueConstraint>();
				vector<string> key_cols;
				if (unique.HasIndex()) {
					key_cols.push_back(::duckdb_compat::Str(table.GetColumn(unique.GetIndex()).GetName()));
				} else {
					key_cols = ::duckdb_compat::Strs(unique.GetColumnNames());
				}
				// A member of a composite key is not unique on its own.
				if (key_cols.size() == 1) {
					unique_cols.push_back(key_cols[0]);
				}
				if (unique.IsPrimaryKey()) {
					pk_cols = std::move(key_cols);
				}
			} else if (constraint->type == ConstraintType::CHECK) {
				auto &chk = constraint->Cast<CheckConstraint>();
				string expr_str = chk.expression ? chk.expression->ToString() : chk.ToString();
				if (!expr_str.empty() &&
				    std::find(rel.check_constraints.begin(), rel.check_constraints.end(), expr_str) ==
				        rel.check_constraints.end()) {
					rel.check_constraints.push_back(std::move(expr_str));
				}
			} else if (constraint->type == ConstraintType::FOREIGN_KEY) {
				auto &fk = constraint->Cast<ForeignKeyConstraint>();
				auto fk_cols = ::duckdb_compat::Strs(fk.fk_columns);
				auto ref_pk_cols = ::duckdb_compat::Strs(fk.pk_columns);
				string other_schema = ::duckdb_compat::Str(fk.info.schema);
				if (other_schema.empty()) {
					other_schema = sch_name;
				}
				const string other_table = ::duckdb_compat::Str(fk.info.table);
				const string other_qualified =
				    BuildQualifiedSql(cat_name, other_schema, other_table);

				DecideSqlForeignKey edge;
				if (fk.info.type == ForeignKeyType::FK_TYPE_PRIMARY_KEY_TABLE) {
					edge.from_relation = other_qualified;
					edge.from_columns = std::move(fk_cols);
					edge.to_relation = rel.qualified_sql;
					edge.to_columns = std::move(ref_pk_cols);
				} else {
					edge.from_relation = rel.qualified_sql;
					edge.from_columns = std::move(fk_cols);
					edge.to_relation = other_qualified;
					edge.to_columns = std::move(ref_pk_cols);
				}
				AppendUniqueFk(rel.foreign_keys, edge);
			}
		}

		for (const auto &col_def : table.GetColumns().Logical()) {
			DecideSqlColumn col;
			col.name = ::duckdb_compat::Str(col_def.GetName());
			col.type_name = col_def.GetType().ToString();
			col.category = CategorizeType(col_def.GetType());
			if (!col_def.Comment().IsNull()) {
				col.comment = col_def.Comment().ToString();
			}
			col.is_pk = ContainsCaseInsensitive(pk_cols, col.name);
			col.is_not_null = col.is_pk || ContainsCaseInsensitive(not_null_cols, col.name);
			col.is_unique = ContainsCaseInsensitive(unique_cols, col.name);
			col.has_default = col_def.HasDefaultValue();
			if (col.has_default) {
				col.default_sql = col_def.DefaultValue().ToString();
			}
			col.enum_values = ExtractEnumValues(col_def.GetType());
			rel.columns.push_back(std::move(col));
		}
	} else {
		auto &view = entry.Cast<ViewCatalogEntry>();
		view.BindView(context, BindViewAction::FORCE_REBIND);
		auto info = view.GetColumnInfo();
		if (info) {
			const idx_t col_count = std::min(info->names.size(), info->types.size());
			for (idx_t i = 0; i < col_count; ++i) {
				DecideSqlColumn col;
				col.name = ::duckdb_compat::Str(info->names[i]);
				col.type_name = info->types[i].ToString();
				col.category = CategorizeType(info->types[i]);
				auto cmt = view.GetColumnComment(i);
				if (!cmt.IsNull()) {
					col.comment = cmt.ToString();
				}
				col.enum_values = ExtractEnumValues(info->types[i]);
				rel.columns.push_back(std::move(col));
			}
		}
	}
}

} // namespace

bool DecideDescribeCatalogEntry(ClientContext &context, CatalogEntry &entry, DecideSqlRelation &rel_out) {
	if (entry.internal || (entry.type != CatalogType::TABLE_ENTRY && entry.type != CatalogType::VIEW_ENTRY)) {
		return false;
	}
	auto rel = DescribeEntryHeader(entry, entry.ParentSchema(), DefaultCatalogName(context));
	DescribeEntryColumns(context, entry, rel);
	rel_out = std::move(rel);
	return true;
}

vector<DecideSqlRelation> DecideIntrospectCatalog(ClientContext &context, const DecideSqlScope &scope,
                                                  vector<string> *skipped_notes) {
	vector<DecideSqlRelation> relations;

	const string default_catalog = DefaultCatalogName(context);

	vector<reference<SchemaCatalogEntry>> schemas;
	try {
		schemas = Catalog::GetAllSchemas(context);
	} catch (const std::exception &ex) {
		if (skipped_notes) {
			skipped_notes->push_back(string("Catalog::GetAllSchemas failed: ") + ex.what());
		}
		return relations;
	} catch (...) {
		if (skipped_notes) {
			skipped_notes->push_back("Catalog::GetAllSchemas failed with unknown exception");
		}
		return relations;
	}

	for (auto &schema_ref : schemas) {
		auto &schema = schema_ref.get();
		const string cat_name = ::duckdb_compat::Str(schema.catalog.GetName());
		const string sch_name = ::duckdb_compat::Str(schema.name);

		if (StringUtil::CIEquals(cat_name, "system") || StringUtil::CIEquals(sch_name, "information_schema") ||
		    StringUtil::CIEquals(sch_name, "pg_catalog")) {
			continue;
		}
		if (!scope.catalog.empty() && !StringUtil::CIEquals(cat_name, scope.catalog)) {
			continue;
		}
		if (!scope.schema.empty() && !StringUtil::CIEquals(sch_name, scope.schema)) {
			continue;
		}

		vector<reference<CatalogEntry>> entries;
		try {
			schema.Scan(context, CatalogType::TABLE_ENTRY, [&](CatalogEntry &entry) {
				if (entry.internal) {
					return;
				}
				if (entry.type != CatalogType::TABLE_ENTRY && entry.type != CatalogType::VIEW_ENTRY) {
					return;
				}
				entries.push_back(entry);
			});
		} catch (const std::exception &ex) {
			if (skipped_notes) {
				skipped_notes->push_back(cat_name + "." + sch_name + ": " + ex.what());
			}
			continue;
		} catch (...) {
			if (skipped_notes) {
				skipped_notes->push_back(cat_name + "." + sch_name + ": unknown error");
			}
			continue;
		}

		// Inspect & bind entries AFTER schema.Scan releases the CatalogSet lock.
		for (auto &entry_ref : entries) {
			auto &entry = entry_ref.get();
			try {
				auto rel = DescribeEntryHeader(entry, schema, default_catalog);
				if (!MatchesScopeTables(rel, scope.tables)) {
					continue;
				}
				DescribeEntryColumns(context, entry, rel);
				relations.push_back(std::move(rel));
			} catch (const std::exception &ex) {
				if (skipped_notes) {
					skipped_notes->push_back(cat_name + "." + sch_name + "." + ::duckdb_compat::Str(entry.name) +
					                         ": " + ex.what());
				}
			} catch (...) {
				if (skipped_notes) {
					skipped_notes->push_back(cat_name + "." + sch_name + "." + ::duckdb_compat::Str(entry.name) +
					                         ": unknown error");
				}
			}
		}
	}

	std::sort(relations.begin(), relations.end(), [](const DecideSqlRelation &a, const DecideSqlRelation &b) {
		return a.qualified_sql < b.qualified_sql;
	});

	if (scope.sample_values) {
		for (auto &rel : relations) {
			DecidePopulateSampleValues(context, rel, scope.sample_limit);
		}
	}

	return relations;
}

string SynthesizeTablePegTemplate(const DecideSqlRelation &primary, const vector<DecideSqlRelation> &fk_neighbors,
                                  const DecideSqlScope &scope) {
	(void)scope;
	std::ostringstream os;
	const string primary_alias = "t0";

	os << "FROM " << primary.qualified_sql << " AS " << primary_alias << "\n";

	struct JoinedNeighbor {
		const DecideSqlRelation *rel;
		string alias;
		vector<std::pair<string, string>> on_pairs;
	};

	vector<JoinedNeighbor> joined_neighbors;
	for (const auto &neighbor : fk_neighbors) {
		if (StringUtil::CIEquals(neighbor.qualified_sql, primary.qualified_sql)) {
			continue;
		}
		vector<std::pair<string, string>> on_pairs;
		if (!FindJoinCondition(primary, neighbor, on_pairs) || on_pairs.empty()) {
			continue;
		}
		const string neighbor_alias = "t" + std::to_string(joined_neighbors.size() + 1);
		joined_neighbors.push_back({&neighbor, neighbor_alias, std::move(on_pairs)});
	}

	for (const auto &jn : joined_neighbors) {
		os << "JOIN? " << jn.rel->qualified_sql << " AS " << jn.alias << " ON ";
		for (size_t p = 0; p < jn.on_pairs.size(); ++p) {
			if (p > 0) {
				os << " AND ";
			}
			os << primary_alias << "." << QuoteIdent(jn.on_pairs[p].first) << " = " << jn.alias << "."
			   << QuoteIdent(jn.on_pairs[p].second);
		}
		os << "\n";
	}

	const DecideSqlColumn *first_temporal = nullptr;
	const DecideSqlColumn *first_string = nullptr;
	vector<string> dim_candidates;
	std::unordered_set<string> dim_seen;
	auto add_dim = [&](const string &expr, size_t max_dims) {
		if (dim_candidates.size() < max_dims && dim_seen.insert(StringUtil::Lower(expr)).second) {
			dim_candidates.push_back(expr);
		}
	};

	for (const auto &col : primary.columns) {
		if (!first_temporal && col.category == "temporal") {
			first_temporal = &col;
		}
		if (!first_string && col.category == "string") {
			first_string = &col;
		}
		if (IsCategoricalStringColumn(primary, col)) {
			add_dim(primary_alias + "." + QuoteIdent(col.name), 14);
		}
	}
	for (const auto &col : primary.columns) {
		if (col.category == "boolean") {
			add_dim(primary_alias + "." + QuoteIdent(col.name), 14);
		}
	}
	// Include integer ID / code / type / categorical columns in ?dim[...] (e.g. VendorID, payment_type, PULocationID).
	for (const auto &col : primary.columns) {
		if (IsCategoricalNumericColumn(primary, col)) {
			add_dim(primary_alias + "." + QuoteIdent(col.name), 14);
		}
	}
	if (dim_candidates.empty()) {
		for (const auto &col : primary.columns) {
			if (col.category == "string") {
				add_dim(primary_alias + "." + QuoteIdent(col.name), 14);
			}
		}
	}

	// Collect numeric measure candidates: prefer non-PK, non-FK, non-ID, non-categorical numeric columns first.
	vector<const DecideSqlColumn *> measure_candidates;
	for (const auto &col : primary.columns) {
		if (col.category == "numeric" && !col.is_pk && !IsForeignKeyColumn(primary, col.name) &&
		    !IsIdLikeColumn(col.name) && !IsCategoricalNumericColumn(primary, col)) {
			if (measure_candidates.size() < 16) {
				measure_candidates.push_back(&col);
			}
		}
	}
	if (measure_candidates.empty()) {
		for (const auto &col : primary.columns) {
			if (col.category == "numeric" && !col.is_pk && !IsForeignKeyColumn(primary, col.name) &&
			    !IsIdLikeColumn(col.name)) {
				if (measure_candidates.size() < 16) {
					measure_candidates.push_back(&col);
				}
			}
		}
	}
	if (measure_candidates.empty()) {
		for (const auto &col : primary.columns) {
			if (col.category == "numeric" && !col.is_pk && !IsForeignKeyColumn(primary, col.name)) {
				if (measure_candidates.size() < 16) {
					measure_candidates.push_back(&col);
				}
			}
		}
	}
	if (measure_candidates.empty()) {
		for (const auto &col : primary.columns) {
			if (col.category == "numeric") {
				if (measure_candidates.size() < 16) {
					measure_candidates.push_back(&col);
				}
			}
		}
	}
	for (const auto &jn : joined_neighbors) {
		if (dim_candidates.size() >= 18) {
			break;
		}
		size_t added_for_neighbor = 0;
		for (const auto &col : jn.rel->columns) {
			if (IsCategoricalStringColumn(*jn.rel, col) || col.category == "boolean") {
				add_dim(jn.alias + "." + QuoteIdent(col.name), 18);
				if (++added_for_neighbor >= 4) {
					break;
				}
			}
		}
		if (added_for_neighbor == 0) {
			for (const auto &col : jn.rel->columns) {
				if (col.category == "string") {
					add_dim(jn.alias + "." + QuoteIdent(col.name), 18);
					break;
				}
			}
		}
	}

	os << "SELECT\n";
	bool need_comma = false;
	if (first_temporal) {
		const string tcol = primary_alias + "." + QuoteIdent(first_temporal->name);
		os << "    ?period[NONE, date_trunc('day', " << tcol << "), date_trunc('week', " << tcol
		   << "), date_trunc('month', " << tcol << "), date_trunc('quarter', " << tcol << "), date_trunc('year', "
		   << tcol << ")] AS period";
		need_comma = true;
	}
	if (!dim_candidates.empty()) {
		if (need_comma) {
			os << ",\n";
		}
		os << "    ?dim[";
		for (const auto &cand : dim_candidates) {
			os << cand << ", ";
		}
		os << "NONE] AS breakdown";
		need_comma = true;
	}
	if (need_comma) {
		os << ",\n";
	}
	if (measure_candidates.size() == 1) {
		os << "    ?agg[SUM, AVG, MIN, MAX, COUNT](" << primary_alias << "." << QuoteIdent(measure_candidates[0]->name)
		   << ") AS metric_value\n";
	} else if (measure_candidates.size() >= 2) {
		os << "    ?agg[SUM, AVG, MIN, MAX, COUNT](?metric[";
		for (size_t i = 0; i < measure_candidates.size(); ++i) {
			if (i > 0) {
				os << ", ";
			}
			os << primary_alias << "." << QuoteIdent(measure_candidates[i]->name);
		}
		os << "]) AS metric_value\n";
	} else {
		os << "    ?agg[COUNT](*) AS metric_value\n";
	}

	vector<string> predicates;
	std::unordered_set<string> used_slot_names;
	if (first_temporal) {
		predicates.push_back(primary_alias + "." + QuoteIdent(first_temporal->name) +
		                     " BETWEEN ?from:DATE AND ?to:DATE");
	}
	if (measure_candidates.size() == 1) {
		predicates.push_back(primary_alias + "." + QuoteIdent(measure_candidates[0]->name) + " >= ?min_val:NUMBER");
	} else if (measure_candidates.size() >= 2) {
		std::ostringstream fp;
		fp << "?filter_metric[";
		for (size_t i = 0; i < measure_candidates.size(); ++i) {
			if (i > 0) {
				fp << ", ";
			}
			fp << primary_alias << "." << QuoteIdent(measure_candidates[i]->name);
		}
		fp << "] >= ?min_val:NUMBER";
		predicates.push_back(fp.str());
	}
	size_t primary_str_filters = 0;
	for (const auto &col : primary.columns) {
		if (IsCategoricalStringColumn(primary, col)) {
			predicates.push_back(BuildStringFilterPredicate(primary_alias, col, used_slot_names));
			if (++primary_str_filters >= 5) {
				break;
			}
		}
	}
	if (primary_str_filters == 0 && first_string) {
		predicates.push_back(BuildStringFilterPredicate(primary_alias, *first_string, used_slot_names));
	}
	size_t primary_bool_filters = 0;
	for (const auto &col : primary.columns) {
		if (col.category == "boolean") {
			const string slot_name = MakeUniqueSlotName(col.name, used_slot_names);
			predicates.push_back(primary_alias + "." + QuoteIdent(col.name) + " = ?filter_" + slot_name + ":BOOL");
			if (++primary_bool_filters >= 3) {
				break;
			}
		}
	}
	for (const auto &jn : joined_neighbors) {
		size_t nb_str_filters = 0;
		for (const auto &col : jn.rel->columns) {
			if (IsCategoricalStringColumn(*jn.rel, col)) {
				predicates.push_back(BuildStringFilterPredicate(jn.alias, col, used_slot_names));
				if (++nb_str_filters >= 2) {
					break;
				}
			}
		}
		if (nb_str_filters == 0) {
			for (const auto &col : jn.rel->columns) {
				if (col.category == "string") {
					predicates.push_back(BuildStringFilterPredicate(jn.alias, col, used_slot_names));
					break;
				}
			}
		}
	}

	for (size_t i = 0; i < predicates.size(); ++i) {
		if (i == 0) {
			os << "WHERE? " << predicates[i] << "\n";
		} else {
			os << "  AND? " << predicates[i] << "\n";
		}
	}

	os << "GROUP BY ALL\n";
	os << "ORDER BY metric_value ?dir[DESC, ASC]\n";
	os << "LIMIT? ?top_n:NUMBER";

	return os.str();
}

namespace {

struct DecideCatalogBindData : public TableFunctionData {
	DecideSqlScope scope;
};

struct DecideCatalogRow {
	string catalog_name;
	string schema_name;
	string relation_name;
	string relation_type;
	string relation_comment;
	string schema_comment;
	string column_name;
	string column_type;
	string category;
	string column_comment;
	bool is_pk = false;
	bool is_not_null = false;
	bool is_unique = false;
	bool has_default = false;
	string default_sql;
	vector<string> enum_values;
	vector<string> foreign_keys;
	vector<string> check_constraints;
};

struct DecideCatalogGlobalState : public GlobalTableFunctionState {
	vector<DecideCatalogRow> rows;
	idx_t offset = 0;
};

Value ToVarcharListValue(const vector<string> &items) {
	vector<Value> vals;
	vals.reserve(items.size());
	for (const auto &s : items) {
		vals.emplace_back(s);
	}
	return Value::LIST(LogicalType::VARCHAR, std::move(vals));
}

unique_ptr<FunctionData> DecideCatalogBind(ClientContext &context, TableFunctionBindInput &input,
                                           vector<LogicalType> &return_types,
                                           duckdb_compat::BindNames &names) {
	(void)context;
	auto data = make_uniq<DecideCatalogBindData>();
	if (auto v = duckdb_compat::FindNamedParameter(input.named_parameters, "catalog")) {
		if (!v->IsNull()) {
			data->scope.catalog = v->ToString();
		}
	}
	if (auto v = duckdb_compat::FindNamedParameter(input.named_parameters, "schema")) {
		if (!v->IsNull()) {
			data->scope.schema = v->ToString();
		}
	}
	if (auto v = duckdb_compat::FindNamedParameter(input.named_parameters, "tables")) {
		if (!v->IsNull() && v->type().id() == LogicalTypeId::LIST) {
			for (const auto &child : ListValue::GetChildren(*v)) {
				if (!child.IsNull()) {
					data->scope.tables.push_back(child.ToString());
				}
			}
		}
	}

	return_types = {
	    LogicalType::VARCHAR,                    // catalog_name
	    LogicalType::VARCHAR,                    // schema_name
	    LogicalType::VARCHAR,                    // relation_name
	    LogicalType::VARCHAR,                    // relation_type
	    LogicalType::VARCHAR,                    // relation_comment
	    LogicalType::VARCHAR,                    // schema_comment
	    LogicalType::VARCHAR,                    // column_name
	    LogicalType::VARCHAR,                    // column_type
	    LogicalType::VARCHAR,                    // category
	    LogicalType::VARCHAR,                    // column_comment
	    LogicalType::BOOLEAN,                    // is_pk
	    LogicalType::BOOLEAN,                    // is_not_null
	    LogicalType::BOOLEAN,                    // is_unique
	    LogicalType::BOOLEAN,                    // has_default
	    LogicalType::VARCHAR,                    // default_sql
	    LogicalType::LIST(LogicalType::VARCHAR), // enum_values
	    LogicalType::LIST(LogicalType::VARCHAR), // foreign_keys
	    LogicalType::LIST(LogicalType::VARCHAR), // check_constraints
	};
	duckdb_compat::AssignBindNames(
	    names, {"catalog_name", "schema_name", "relation_name", "relation_type", "relation_comment", "schema_comment",
	            "column_name", "column_type", "category", "column_comment", "is_pk", "is_not_null", "is_unique",
	            "has_default", "default_sql", "enum_values", "foreign_keys", "check_constraints"});
	return std::move(data);
}

unique_ptr<GlobalTableFunctionState> DecideCatalogInitGlobal(ClientContext &context,
                                                             TableFunctionInitInput &input) {
	auto &bind = input.bind_data->Cast<DecideCatalogBindData>();
	auto state = make_uniq<DecideCatalogGlobalState>();
	auto rels = DecideIntrospectCatalog(context, bind.scope);
	for (const auto &rel : rels) {
		for (const auto &col : rel.columns) {
			DecideCatalogRow row;
			row.catalog_name = rel.catalog;
			row.schema_name = rel.schema;
			row.relation_name = rel.name;
			row.relation_type = rel.is_view ? "VIEW" : "TABLE";
			row.relation_comment = rel.comment;
			row.schema_comment = rel.schema_comment;
			row.column_name = col.name;
			row.column_type = col.type_name;
			row.category = col.category;
			row.column_comment = col.comment;
			row.is_pk = col.is_pk;
			row.is_not_null = col.is_not_null;
			row.is_unique = col.is_unique;
			row.has_default = col.has_default;
			row.default_sql = col.default_sql;
			row.enum_values = col.enum_values;
			for (const auto &fk : rel.foreign_keys) {
				if (StringUtil::CIEquals(fk.from_relation, rel.qualified_sql) &&
				    ContainsCaseInsensitive(fk.from_columns, col.name)) {
					row.foreign_keys.push_back(FormatForeignKeyEdge(fk));
				}
			}
			row.check_constraints = rel.check_constraints;
			state->rows.push_back(std::move(row));
		}
	}
	return std::move(state);
}

void DecideCatalogScan(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
	(void)context;
	auto &state = data_p.global_state->Cast<DecideCatalogGlobalState>();
	const idx_t total = state.rows.size();
	if (state.offset >= total) {
		output.SetCardinality(0);
		return;
	}
	const idx_t count = MinValue<idx_t>(STANDARD_VECTOR_SIZE, total - state.offset);
	for (idx_t i = 0; i < count; ++i) {
		const auto &r = state.rows[state.offset + i];
		output.SetValue(0, i, Value(r.catalog_name));
		output.SetValue(1, i, Value(r.schema_name));
		output.SetValue(2, i, Value(r.relation_name));
		output.SetValue(3, i, Value(r.relation_type));
		output.SetValue(4, i, r.relation_comment.empty() ? Value() : Value(r.relation_comment));
		output.SetValue(5, i, r.schema_comment.empty() ? Value() : Value(r.schema_comment));
		output.SetValue(6, i, Value(r.column_name));
		output.SetValue(7, i, Value(r.column_type));
		output.SetValue(8, i, Value(r.category));
		output.SetValue(9, i, r.column_comment.empty() ? Value() : Value(r.column_comment));
		output.SetValue(10, i, Value::BOOLEAN(r.is_pk));
		output.SetValue(11, i, Value::BOOLEAN(r.is_not_null));
		output.SetValue(12, i, Value::BOOLEAN(r.is_unique));
		output.SetValue(13, i, Value::BOOLEAN(r.has_default));
		output.SetValue(14, i, r.default_sql.empty() ? Value() : Value(r.default_sql));
		output.SetValue(15, i, ToVarcharListValue(r.enum_values));
		output.SetValue(16, i, ToVarcharListValue(r.foreign_keys));
		output.SetValue(17, i, ToVarcharListValue(r.check_constraints));
	}
	state.offset += count;
	output.SetCardinality(count);
}

} // namespace

void RegisterDecideCatalogMetadata(ExtensionLoader &loader) {
	const auto V = LogicalType::VARCHAR;
	const auto LV = LogicalType::LIST(LogicalType::VARCHAR);
	TableFunction func("anofox_decide_catalog", {}, DECIDE_GUARD(DecideCatalogScan),
	                   DECIDE_GUARD(DecideCatalogBind), DecideCatalogInitGlobal);
	duckdb_compat::AddNamedParameter(func, "catalog", V);
	duckdb_compat::AddNamedParameter(func, "schema", V);
	duckdb_compat::AddNamedParameter(func, "tables", LV);
	RegisterTableFunctionWithAlias(
	    loader, std::move(func), "decide_catalog",
	    DecideDocs("Introspect live DuckDB catalog metadata across native, TEMP, and ATTACHed databases (one row per "
	               "column: relation/schema/column comments, PK/NOT NULL/UNIQUE/DEFAULT/CHECK/FK constraints, and "
	               "ENUM allowed values).",
	               "sql",
	               {{{}, {}, "SELECT * FROM decide_catalog();"},
	                {{"catalog", "schema", "tables"},
	                 {V, V, LV},
	                 "SELECT * FROM decide_catalog(schema := 'main', tables := ['tickets']);"}}));
}

} // namespace anofox
} // namespace duckdb
