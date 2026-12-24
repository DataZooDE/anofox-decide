#include "decide_taxonomy.hpp"

#include "anofox_function_alias.hpp"
#include "decide_errors.hpp"
#include "decide_function_docs.hpp"
#include "decide_guard.hpp"
#include "decide_provider.hpp"
#include "decide_remote.hpp"
#include "decide_sql_catalog.hpp"
#include "decide_sql_engine.hpp"
#include "decide_stats.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/mutex.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb_compat.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace duckdb {
namespace anofox {

namespace {

constexpr int64_t DEFAULT_BEAM_WIDTH = 2;
constexpr int64_t MIN_BEAM_WIDTH = 1;
constexpr int64_t MAX_BEAM_WIDTH = 10;
constexpr double DEFAULT_MIN_CONFIDENCE = 0.50;
constexpr int64_t DEFAULT_MAX_DEPTH = 8;
constexpr int64_t MIN_MAX_DEPTH = 1;
constexpr int64_t MAX_MAX_DEPTH = 32;
constexpr int64_t DEFAULT_MAX_ROWS = 10000;
constexpr int64_t MAX_TAXONOMY_NODES = 10000;
constexpr idx_t ROW_BATCH_SIZE = 64;

string TrimCopy(const string &s) {
	size_t start = 0;
	while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
		start++;
	}
	size_t end = s.size();
	while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
		end--;
	}
	return s.substr(start, end - start);
}

bool IsIdentChar(char c) {
	const auto uc = static_cast<unsigned char>(c);
	return std::isalnum(uc) || c == '_';
}

bool ParseRelationParts(const string &input, vector<string> &parts_out) {
	parts_out.clear();
	const string s = TrimCopy(input);
	if (s.empty() || s.size() > 256) {
		return false;
	}
	size_t pos = 0;
	while (pos < s.size()) {
		string part;
		if (s[pos] == '"') {
			pos++;
			while (pos < s.size()) {
				if (s[pos] == '"') {
					if (pos + 1 < s.size() && s[pos + 1] == '"') {
						part.push_back('"');
						pos += 2;
						continue;
					}
					pos++;
					break;
				}
				part.push_back(s[pos++]);
			}
			if (part.empty()) {
				return false;
			}
		} else {
			size_t start = pos;
			while (pos < s.size() && IsIdentChar(s[pos])) {
				pos++;
			}
			if (pos == start) {
				return false;
			}
			part = s.substr(start, pos - start);
		}
		parts_out.push_back(std::move(part));
		if (pos == s.size()) {
			break;
		}
		if (s[pos] != '.') {
			return false;
		}
		pos++;
		if (pos == s.size()) {
			return false;
		}
	}
	return parts_out.size() >= 1 && parts_out.size() <= 3;
}

string BuildQuotedRelation(const vector<string> &parts) {
	string out;
	for (size_t i = 0; i < parts.size(); i++) {
		if (i > 0) {
			out += ".";
		}
		out += KeywordHelper::WriteQuoted(parts[i], '"');
	}
	return out;
}

void ProbeRelationSchema(ClientContext &context, const string &sql, const string &fn_name, const string &role,
                         vector<string> &col_names_out, vector<LogicalType> &col_types_out) {
	const string probe_sql = "SELECT * FROM (" + sql + ") AS _decide_tax_probe LIMIT 0";
	auto stmts = duckdb_compat::ParseStatements(context, probe_sql);
	if (stmts.size() != 1 || stmts[0]->type != StatementType::SELECT_STATEMENT) {
		throw InvalidInputException(DecideMsg(fn_name, role + " must be a single read-only SELECT statement",
		                                      "pass a table name or a SELECT query"));
	}
	auto run_bind = [&]() {
		auto binder = Binder::CreateBinder(context);
		auto bound = binder->Bind(*stmts[0]);
		col_names_out.clear();
		col_types_out.clear();
		for (idx_t i = 0; i < bound.names.size() && i < bound.types.size(); i++) {
			col_names_out.push_back(duckdb_compat::Str(bound.names[i]));
			col_types_out.push_back(bound.types[i]);
		}
	};
	if (context.transaction.HasActiveTransaction()) {
		run_bind();
	} else {
		context.RunFunctionInTransaction(run_bind);
	}
	if (col_names_out.empty()) {
		throw InvalidInputException(DecideMsg(fn_name, role + " query returns zero columns"));
	}
}

void ValidateAndResolveRelation(ClientContext &context, const string &raw_input, const string &fn_name,
                                const string &role, string &sql_out, vector<string> &col_names_out,
                                vector<LogicalType> &col_types_out, DecideSqlRelation &matched_rel_out,
                                bool &has_rel_out) {
	has_rel_out = false;
	const string trimmed = TrimCopy(raw_input);
	if (trimmed.empty()) {
		throw InvalidInputException(
		    DecideMsg(fn_name, role + " cannot be empty", "pass a table/view name or a single SELECT query"));
	}

	vector<string> rel_parts;
	if (ParseRelationParts(trimmed, rel_parts)) {
		const string quoted_rel = BuildQuotedRelation(rel_parts);
		const string rel_sql = "SELECT * FROM " + quoted_rel;
		string bind_err;
		auto verified = VerifyDecideSqlBind(context, rel_sql, bind_err);
		if (!verified) {
			throw InvalidInputException(DecideMsg(fn_name, "invalid " + role + " '" + trimmed + "': " + bind_err,
			                                      "pass an existing table/view name or a single SELECT query"));
		}
		sql_out = rel_sql;

		DecideSqlScope scope;
		if (rel_parts.size() == 3) {
			scope.catalog = rel_parts[0];
			scope.schema = rel_parts[1];
			scope.tables = {rel_parts[2]};
		} else if (rel_parts.size() == 2) {
			scope.schema = rel_parts[0];
			scope.tables = {rel_parts[1]};
		} else {
			scope.tables = {rel_parts[0]};
		}
		auto rels = DecideIntrospectCatalog(context, scope);
		if (rels.empty() && rel_parts.size() == 2) {
			DecideSqlScope cat_scope;
			cat_scope.catalog = rel_parts[0];
			cat_scope.tables = {rel_parts[1]};
			rels = DecideIntrospectCatalog(context, cat_scope);
		}
		if (!rels.empty()) {
			matched_rel_out = std::move(rels[0]);
			has_rel_out = true;
			if (StringUtil::CIEquals(matched_rel_out.catalog, "temp")) {
				throw InvalidInputException(DecideMsg(
				    fn_name,
				    "TEMP table '" + trimmed + "' is not visible to the separate read-only scan connection",
				    "COMMIT or materialize into a non-TEMP table first"));
			}
		}
		ProbeRelationSchema(context, sql_out, fn_name, role, col_names_out, col_types_out);
		return;
	}

	string bind_err;
	auto verified = VerifyDecideSqlBind(context, trimmed, bind_err);
	if (!verified) {
		throw InvalidInputException(DecideMsg(
		    fn_name, role + " must be a relation name or a single read-only SELECT statement (" + bind_err + ")",
		    "pass a table/view name or a single SELECT query"));
	}
	sql_out = verified->ToString();
	ProbeRelationSchema(context, sql_out, fn_name, role, col_names_out, col_types_out);
}

idx_t FindColumnCI(const vector<string> &cols, const string &target) {
	for (idx_t i = 0; i < cols.size(); i++) {
		if (StringUtil::CIEquals(cols[i], target)) {
			return i;
		}
	}
	return DConstants::INVALID_INDEX;
}

string BaseRelationName(const string &rel_name) {
	auto dot = rel_name.rfind('.');
	string tail = (dot == string::npos) ? rel_name : rel_name.substr(dot + 1);
	if (tail.size() >= 2 && tail.front() == '"' && tail.back() == '"') {
		tail = tail.substr(1, tail.size() - 2);
	}
	return tail;
}

struct TaxonomyNode {
	string id;
	string parent_id;
	string label;
	string description;
	vector<idx_t> children;
};

struct TaxonomyGraph {
	vector<TaxonomyNode> nodes;
	vector<idx_t> roots;
	unordered_map<string, idx_t> id_to_idx;
};

struct BeamCandidate {
	int64_t node_idx = -1; // -1 = virtual ROOT_SENTINEL
	double confidence = 1.0;
	vector<double> level_probs;
	vector<string> path_ids;
	vector<string> path_labels;
	bool abstained = false;
	bool terminal = false;
};

struct ClassifiedRowOut {
	string row_id;
	string text;
	bool has_text = false;
	string leaf_id;
	string leaf_label;
	string path;
	vector<string> path_ids;
	double confidence = 0.0;
	vector<double> level_probs;
	bool abstained = false;
	bool has_leaf = false;
	string runner_up_path;
	double runner_up_confidence = 0.0;
	bool has_runner_up = false;
};

struct DecideTaxonomyBindData : public TableFunctionData {
	string source_raw;
	string source_sql;
	vector<string> source_col_names;
	vector<LogicalType> source_col_types;
	string text_col;
	idx_t text_col_idx = DConstants::INVALID_INDEX;
	string row_id_col;
	idx_t row_id_col_idx = DConstants::INVALID_INDEX;

	string taxonomy_raw;
	string taxonomy_sql;
	string taxonomy_comment;
	vector<string> tax_col_names;
	vector<LogicalType> tax_col_types;
	string id_col;
	idx_t id_col_idx = DConstants::INVALID_INDEX;
	string parent_col;
	idx_t parent_col_idx = DConstants::INVALID_INDEX;
	string label_col;
	idx_t label_col_idx = DConstants::INVALID_INDEX;
	string desc_col;
	idx_t desc_col_idx = DConstants::INVALID_INDEX;

	int64_t beam_width = DEFAULT_BEAM_WIDTH;
	double min_confidence = DEFAULT_MIN_CONFIDENCE;
	int64_t max_depth = DEFAULT_MAX_DEPTH;
	int64_t max_rows = DEFAULT_MAX_ROWS;
	string model;
	string provider;
	bool model_from_setting = true;
	bool local_only = false;

	mutable mutex pin_lock;
	mutable optional_idx pinned_query;
	mutable std::unordered_map<string, DecideModelEntry> pinned_models;

	DecideModelEntry ResolvePinnedModel(ClientContext &context, const char *fn_name) const {
		string effective_model = model;
		bool from_setting = model_from_setting;
		if (effective_model.empty()) {
			effective_model = DecideDefaultModel(context);
			from_setting = true;
		}
		const idx_t q = context.transaction.GetActiveQuery();
		std::lock_guard<std::mutex> guard(pin_lock);
		if (!pinned_query.IsValid() || pinned_query.GetIndex() != q) {
			pinned_models.clear();
			pinned_query = q;
		}
		auto it = pinned_models.find(effective_model);
		if (it != pinned_models.end()) {
			if (local_only) {
				RequireLocalOnlyModel(it->second, fn_name);
			}
			return it->second;
		}
		auto entry = DecideResolveModel(context, fn_name, effective_model, from_setting, local_only);
		pinned_models.emplace(effective_model, entry);
		return entry;
	}
};

struct DecideTaxonomyGlobalState : public GlobalTableFunctionState {
	TaxonomyGraph taxonomy;
	DecideModelEntry pinned_model;
	unique_ptr<Connection> conn;
	unique_ptr<QueryResult> query_res;
	idx_t global_row_idx = 0;
	idx_t total_rows = 0;
	std::atomic<idx_t> rows_scored {0};
	std::atomic<bool> scan_finished {false};
	vector<ClassifiedRowOut> out_buffer;
	idx_t out_offset = 0;
	DecideStatsCollector stats;

	idx_t MaxThreads() const override {
		return 1;
	}
};

TaxonomyGraph LoadAndValidateTaxonomy(Connection &conn, const DecideTaxonomyBindData &bind, const char *fn_name) {
	const string tax_sql = "SELECT * FROM (" + bind.taxonomy_sql + ") AS _decide_tax_tbl LIMIT " +
	                       std::to_string(MAX_TAXONOMY_NODES + 1);
	auto res = conn.Query(tax_sql);
	if (!res || res->HasError()) {
		const string err = res ? res->GetError() : "unknown query error";
		if (err.find("does not exist") != string::npos || err.find("Catalog Error") != string::npos) {
			throw InvalidInputException(DecideMsg(
			    fn_name, "failed to read taxonomy_table: " + err,
			    "TEMP tables and uncommitted transaction tables are not visible to a separate read-only scan "
			    "connection; COMMIT or materialize into a non-TEMP table first"));
		}
		throw InvalidInputException(DecideMsg(fn_name, "failed to read taxonomy_table: " + err));
	}

	TaxonomyGraph graph;
	while (true) {
		auto chunk = res->Fetch();
		if (!chunk || chunk->size() == 0) {
			break;
		}
		for (idx_t r = 0; r < chunk->size(); r++) {
			if (graph.nodes.size() >= static_cast<idx_t>(MAX_TAXONOMY_NODES)) {
				throw InvalidInputException(DecideMsg(
				    fn_name,
				    "taxonomy_table exceeds maximum node limit (" + std::to_string(MAX_TAXONOMY_NODES) + ")",
				    "filter taxonomy_table to <= " + std::to_string(MAX_TAXONOMY_NODES) + " nodes"));
			}
			Value id_val = chunk->GetValue(bind.id_col_idx, r);
			if (id_val.IsNull()) {
				throw InvalidInputException(
				    DecideMsg(fn_name, "taxonomy node id cannot be NULL", "ensure every taxonomy row has a non-NULL id"));
			}
			string node_id = TrimCopy(id_val.ToString());
			if (node_id.empty()) {
				throw InvalidInputException(DecideMsg(fn_name, "taxonomy node id cannot be empty",
				                                      "ensure every taxonomy row has a non-empty id"));
			}
			if (graph.id_to_idx.find(node_id) != graph.id_to_idx.end()) {
				throw InvalidInputException(
				    DecideMsg(fn_name, "duplicate taxonomy node id '" + node_id + "'",
				              "ensure taxonomy id_col values are unique"));
			}

			string parent_id;
			Value parent_val = chunk->GetValue(bind.parent_col_idx, r);
			if (!parent_val.IsNull()) {
				parent_id = TrimCopy(parent_val.ToString());
			}

			string label = node_id;
			Value label_val = chunk->GetValue(bind.label_col_idx, r);
			if (!label_val.IsNull()) {
				string trimmed_lbl = TrimCopy(label_val.ToString());
				if (!trimmed_lbl.empty()) {
					label = std::move(trimmed_lbl);
				}
			}

			string desc;
			if (bind.desc_col_idx != DConstants::INVALID_INDEX) {
				Value desc_val = chunk->GetValue(bind.desc_col_idx, r);
				if (!desc_val.IsNull()) {
					desc = TrimCopy(desc_val.ToString());
				}
			}

			const idx_t idx = graph.nodes.size();
			graph.id_to_idx.emplace(node_id, idx);
			TaxonomyNode node;
			node.id = std::move(node_id);
			node.parent_id = std::move(parent_id);
			node.label = std::move(label);
			node.description = std::move(desc);
			graph.nodes.push_back(std::move(node));
		}
	}

	if (graph.nodes.empty()) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "taxonomy_table is empty", "insert at least one root taxonomy node"));
	}

	// Link parents and check for orphan parent_ids.
	for (idx_t i = 0; i < graph.nodes.size(); i++) {
		const string &pid = graph.nodes[i].parent_id;
		if (pid.empty()) {
			graph.roots.push_back(i);
			continue;
		}
		auto pit = graph.id_to_idx.find(pid);
		if (pit == graph.id_to_idx.end()) {
			throw InvalidInputException(DecideMsg(
			    fn_name,
			    "orphan parent_id '" + pid + "' on taxonomy node '" + graph.nodes[i].id + "'",
			    "ensure every non-null parent_id references an existing taxonomy node id"));
		}
		if (pit->second == i) {
			throw InvalidInputException(
			    DecideMsg(fn_name, "cycle detected in taxonomy at node '" + graph.nodes[i].id + "'",
			              "remove the self-referencing parent_id"));
		}
		graph.nodes[pit->second].children.push_back(i);
	}

	// DFS 3-color cycle check (0 = unvisited, 1 = visiting, 2 = visited) following parent_id pointers.
	vector<uint8_t> color(graph.nodes.size(), 0);
	for (idx_t start = 0; start < graph.nodes.size(); start++) {
		if (color[start] != 0) {
			continue;
		}
		vector<idx_t> chain;
		idx_t cur = start;
		while (true) {
			if (color[cur] == 2) {
				break;
			}
			if (color[cur] == 1) {
				throw InvalidInputException(
				    DecideMsg(fn_name, "cycle detected in taxonomy at node '" + graph.nodes[cur].id + "'",
				              "remove the circular parent_id reference"));
			}
			color[cur] = 1;
			chain.push_back(cur);
			const string &pid = graph.nodes[cur].parent_id;
			if (pid.empty()) {
				break;
			}
			cur = graph.id_to_idx.at(pid);
		}
		for (idx_t idx : chain) {
			color[idx] = 2;
		}
	}

	if (graph.roots.empty()) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "taxonomy_table has no root nodes (parent_id IS NULL or '')",
		              "add at least one root node with parent_id IS NULL"));
	}

	return graph;
}

string JoinPath(const vector<string> &labels) {
	string out;
	for (size_t i = 0; i < labels.size(); i++) {
		if (i > 0) {
			out += " > ";
		}
		out += labels[i];
	}
	return out;
}

string BuildChoiceInstruction(const TaxonomyGraph &tax, int64_t parent_idx, const string &taxonomy_comment) {
	string inst = (parent_idx < 0)
	                  ? string("Select the best matching top-level category")
	                  : ("Select the best matching subcategory under '" + tax.nodes[static_cast<idx_t>(parent_idx)].label +
	                     "'");
	if (!taxonomy_comment.empty()) {
		inst += " (" + taxonomy_comment + ")";
	}
	return inst;
}

struct ExpandTask {
	idx_t row_idx;
	BeamCandidate parent;
	vector<idx_t> children;
	vector<string> options;
	vector<string> base_options;
	unordered_map<string, idx_t> opt_to_child;
	unordered_map<string, idx_t> base_opt_to_first_child;
};

void ClassifyRowSlice(ClientContext &context, const DecideTaxonomyBindData &bind, DecideTaxonomyGlobalState &gstate,
                      const vector<string> &row_ids, const vector<string> &texts, const vector<bool> &has_texts,
                      idx_t start_idx, idx_t count) {
	vector<vector<BeamCandidate>> beams(count);
	for (idx_t r = 0; r < count; r++) {
		if (has_texts[start_idx + r]) {
			BeamCandidate root_cand;
			root_cand.node_idx = -1;
			root_cand.confidence = 1.0;
			beams[r].push_back(std::move(root_cand));
		}
	}

	const TaxonomyGraph &tax = gstate.taxonomy;
	for (int64_t depth = 0; depth < bind.max_depth; depth++) {
		vector<vector<BeamCandidate>> next_beams(count);
		vector<ExpandTask> tasks;
		bool any_non_terminal = false;

		for (idx_t r = 0; r < count; r++) {
			if (!has_texts[start_idx + r]) {
				continue;
			}
			for (const auto &b : beams[r]) {
				if (b.terminal) {
					next_beams[r].push_back(b);
					continue;
				}
				const vector<idx_t> &children =
				    (b.node_idx < 0) ? tax.roots : tax.nodes[static_cast<idx_t>(b.node_idx)].children;
				if (children.empty()) {
					BeamCandidate done = b;
					done.terminal = true;
					next_beams[r].push_back(std::move(done));
					continue;
				}
				if (children.size() == 1) {
					// Single-child deterministic advance: 0 model calls, p_child = 1.0.
					const idx_t cidx = children[0];
					const auto &cnode = tax.nodes[cidx];
					BeamCandidate adv = b;
					adv.node_idx = static_cast<int64_t>(cidx);
					adv.confidence = b.confidence * 1.0;
					adv.level_probs.push_back(1.0);
					adv.path_ids.push_back(cnode.id);
					adv.path_labels.push_back(cnode.label);
					adv.terminal = cnode.children.empty();
					if (!adv.terminal) {
						any_non_terminal = true;
					}
					next_beams[r].push_back(std::move(adv));
					continue;
				}

				ExpandTask t;
				t.row_idx = r;
				t.parent = b;
				t.children = children;
				unordered_set<string> used_opts;
				for (idx_t cidx : children) {
					const auto &cnode = tax.nodes[cidx];
					string base_opt =
					    cnode.description.empty() ? cnode.label : (cnode.label + " — " + cnode.description);
					t.base_opt_to_first_child.emplace(base_opt, cidx);
					string opt = base_opt;
					if (!used_opts.insert(opt).second) {
						opt += " [" + cnode.id + "]";
						used_opts.insert(opt);
					}
					t.opt_to_child.emplace(opt, cidx);
					t.options.push_back(std::move(opt));
					t.base_options.push_back(std::move(base_opt));
				}
				tasks.push_back(std::move(t));
			}
		}

		if (!tasks.empty()) {
			vector<DecideBatchRequest> requests;
			requests.reserve(tasks.size());
			for (size_t ti = 0; ti < tasks.size(); ti++) {
				const auto &t = tasks[ti];
				DecideBatchRequest req;
				req.entry = gstate.pinned_model;
				req.local_only = bind.local_only;
				req.ids_are_numbers = true;
				req.state = texts[start_idx + t.row_idx];
				DecideQuestion q;
				q.id = "d" + std::to_string(depth) + "_t" + std::to_string(ti);
				q.kind = "choice";
				q.instruction = BuildChoiceInstruction(tax, t.parent.node_idx, bind.taxonomy_comment);
				q.options = t.options;
				req.questions.push_back(std::move(q));
				requests.push_back(std::move(req));
			}

			vector<vector<DecideAnswer>> answers;
			{
				DecideScopedStats stats_scope(&gstate.stats);
				answers = DecideEvaluateBatch(context, requests, "decide_classify_tree");
			}

			if (answers.size() != tasks.size()) {
				throw InvalidInputException(
				    DecideMsg("decide_classify_tree",
				              "model '" + gstate.pinned_model.id + "' (" + gstate.pinned_model.provider +
				                  ") returned " + std::to_string(answers.size()) + " answers for " +
				                  std::to_string(tasks.size()) + " requests"));
			}

			for (size_t ti = 0; ti < tasks.size(); ti++) {
				const auto &t = tasks[ti];
				if (answers[ti].empty()) {
					throw InvalidInputException(
					    DecideMsg("decide_classify_tree",
					              "model '" + gstate.pinned_model.id + "' (" + gstate.pinned_model.provider +
					                  ") returned empty answer vector for task " + std::to_string(ti)));
				}
				const DecideAnswer &ans = answers[ti][0];
				if (ans.refused || ans.distribution.empty()) {
					BeamCandidate abst = t.parent;
					abst.abstained = true;
					abst.terminal = true;
					next_beams[t.row_idx].push_back(std::move(abst));
					continue;
				}

				// Map distribution strictly by exact option label (never positional!).
				unordered_map<string, double> prob_by_opt;
				for (const auto &kv : ans.distribution) {
					if (std::isfinite(kv.second) && kv.second >= 0.0) {
						prob_by_opt[kv.first] = std::min(1.0, kv.second);
					}
				}
				if (prob_by_opt.empty()) {
					BeamCandidate abst = t.parent;
					abst.abstained = true;
					abst.terminal = true;
					next_beams[t.row_idx].push_back(std::move(abst));
					continue;
				}

				double best_child_p = -1.0;
				vector<std::pair<idx_t, std::pair<double, double>>> expanded; // (cidx, (p_new, p_child))
				expanded.reserve(t.children.size());
				unordered_set<string> used_base_fallback;
				for (size_t oi = 0; oi < t.options.size(); oi++) {
					const auto &opt = t.options[oi];
					auto oit = t.opt_to_child.find(opt);
					auto pit = prob_by_opt.find(opt);
					idx_t target_cidx = 0;
					if (oit != t.opt_to_child.end() && pit != prob_by_opt.end()) {
						target_cidx = oit->second;
					} else {
						// Fallback: if duplicate sibling labels were [id]-suffixed and the model echoed
						// the plain un-suffixed label, assign it deterministically to the first matching child.
						const auto &base_opt = t.base_options[oi];
						auto bpit = prob_by_opt.find(base_opt);
						auto bcit = t.base_opt_to_first_child.find(base_opt);
						if (bpit == prob_by_opt.end() || bcit == t.base_opt_to_first_child.end() ||
						    !used_base_fallback.insert(base_opt).second) {
							continue;
						}
						pit = bpit;
						target_cidx = bcit->second;
					}
					const double p_child = pit->second;
					const double p_new = t.parent.confidence * p_child;
					if (p_new > best_child_p) {
						best_child_p = p_new;
					}
					expanded.emplace_back(target_cidx, std::make_pair(p_new, p_child));
				}

				if (expanded.empty()) {
					BeamCandidate abst = t.parent;
					abst.abstained = true;
					abst.terminal = true;
					next_beams[t.row_idx].push_back(std::move(abst));
					continue;
				}

				// Early abstention: if depth > 0 and parent >= min_confidence while best child < min_confidence,
				// retain parent as an abstained terminal candidate instead of forcing a low-confidence guess.
				if (depth > 0 && t.parent.confidence >= bind.min_confidence && best_child_p < bind.min_confidence) {
					BeamCandidate abst = t.parent;
					abst.abstained = true;
					abst.terminal = true;
					next_beams[t.row_idx].push_back(std::move(abst));
					continue;
				}

				for (const auto &item : expanded) {
					const idx_t cidx = item.first;
					const double p_new = item.second.first;
					const double p_child = item.second.second;
					const auto &cnode = tax.nodes[cidx];

					BeamCandidate cand = t.parent;
					cand.node_idx = static_cast<int64_t>(cidx);
					cand.confidence = p_new;
					cand.level_probs.push_back(p_child);
					cand.path_ids.push_back(cnode.id);
					cand.path_labels.push_back(cnode.label);
					cand.terminal = cnode.children.empty();
					if (cand.terminal && cand.confidence < bind.min_confidence) {
						cand.abstained = true;
					}
					if (!cand.terminal) {
						any_non_terminal = true;
					}
					next_beams[t.row_idx].push_back(std::move(cand));
				}
			}
		}

		for (idx_t r = 0; r < count; r++) {
			auto &nb = next_beams[r];
			std::sort(nb.begin(), nb.end(), [&bind](const BeamCandidate &a, const BeamCandidate &b) {
				const bool a_ok = !a.abstained && a.confidence >= bind.min_confidence;
				const bool b_ok = !b.abstained && b.confidence >= bind.min_confidence;
				if (a_ok != b_ok) {
					return a_ok;
				}
				if (std::fabs(a.confidence - b.confidence) > 1e-12) {
					return a.confidence > b.confidence;
				}
				if (a.abstained != b.abstained) {
					return !a.abstained;
				}
				return a.path_ids < b.path_ids;
			});
			if (nb.size() > static_cast<size_t>(bind.beam_width)) {
				nb.resize(static_cast<size_t>(bind.beam_width));
			}
			beams[r] = std::move(nb);
		}

		if (!any_non_terminal) {
			break;
		}
	}

	for (idx_t r = 0; r < count; r++) {
		ClassifiedRowOut out;
		out.row_id = row_ids[start_idx + r];
		out.text = texts[start_idx + r];
		out.has_text = has_texts[start_idx + r];

		if (!out.has_text || beams[r].empty() || beams[r][0].node_idx < 0) {
			out.abstained = true;
			out.has_leaf = false;
			out.confidence = 0.0;
			gstate.out_buffer.push_back(std::move(out));
			continue;
		}

		const auto &best = beams[r][0];
		const auto &bnode = tax.nodes[static_cast<idx_t>(best.node_idx)];
		out.has_leaf = true;
		out.leaf_id = bnode.id;
		out.leaf_label = bnode.label;
		out.path = JoinPath(best.path_labels);
		out.path_ids = best.path_ids;
		out.confidence = best.confidence;
		out.level_probs = best.level_probs;
		out.abstained = best.abstained || (best.confidence < bind.min_confidence);

		if (beams[r].size() >= 2 && beams[r][1].node_idx >= 0) {
			out.has_runner_up = true;
			out.runner_up_path = JoinPath(beams[r][1].path_labels);
			out.runner_up_confidence = beams[r][1].confidence;
		}

		gstate.out_buffer.push_back(std::move(out));
	}
}

void ClassifyNextChunk(ClientContext &context, const DecideTaxonomyBindData &bind, DecideTaxonomyGlobalState &gstate) {
	if (gstate.scan_finished.load(std::memory_order_relaxed) || !gstate.query_res) {
		gstate.scan_finished.store(true, std::memory_order_relaxed);
		return;
	}
	auto chunk = gstate.query_res->Fetch();
	if (!chunk || chunk->size() == 0) {
		gstate.scan_finished.store(true, std::memory_order_relaxed);
		return;
	}

	const idx_t nrows = chunk->size();
	if (gstate.global_row_idx + nrows > static_cast<idx_t>(bind.max_rows)) {
		gstate.scan_finished.store(true, std::memory_order_relaxed);
		throw InvalidInputException(
		    DecideMsg("decide_classify_tree", "source exceeds max_rows (" + std::to_string(bind.max_rows) + ")",
		              "pass max_rows := <N> or filter source with SELECT ... WHERE ..."));
	}

	vector<string> row_ids(nrows);
	vector<string> texts(nrows);
	vector<bool> has_texts(nrows, false);
	for (idx_t r = 0; r < nrows; r++) {
		const idx_t row_num = gstate.global_row_idx + r + 1;
		if (bind.row_id_col_idx != DConstants::INVALID_INDEX) {
			Value idv = chunk->GetValue(bind.row_id_col_idx, r);
			row_ids[r] = idv.IsNull() ? std::to_string(row_num) : idv.ToString();
		} else {
			row_ids[r] = std::to_string(row_num);
		}
		Value tv = chunk->GetValue(bind.text_col_idx, r);
		if (!tv.IsNull()) {
			string ts = TrimCopy(tv.ToString());
			if (!ts.empty()) {
				texts[r] = std::move(ts);
				has_texts[r] = true;
			}
		}
	}
	gstate.global_row_idx += nrows;

	gstate.out_buffer.clear();
	gstate.out_offset = 0;
	for (idx_t offset = 0; offset < nrows; offset += ROW_BATCH_SIZE) {
		const idx_t slice_cnt = std::min(ROW_BATCH_SIZE, nrows - offset);
		ClassifyRowSlice(context, bind, gstate, row_ids, texts, has_texts, offset, slice_cnt);
	}
	gstate.rows_scored.fetch_add(nrows, std::memory_order_relaxed);
}

unique_ptr<FunctionData> DecideTaxonomyBind(ClientContext &context, TableFunctionBindInput &input,
                                            vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	const char *fn_name = "decide_classify_tree";
	if (input.inputs.size() < 3 || input.inputs[0].IsNull() || input.inputs[1].IsNull() || input.inputs[2].IsNull()) {
		throw InvalidInputException(DecideMsg(
		    fn_name, "source, text_col, and taxonomy_table are required and cannot be NULL",
		    "call decide_classify_tree('<source>', '<text_col>', '<taxonomy_table>')"));
	}

	auto data = make_uniq<DecideTaxonomyBindData>();
	data->source_raw = input.inputs[0].ToString();
	data->text_col = TrimCopy(input.inputs[1].ToString());
	data->taxonomy_raw = input.inputs[2].ToString();
	if (data->text_col.empty()) {
		throw InvalidInputException(DecideMsg(fn_name, "text_col cannot be empty"));
	}

	for (const auto &kv : input.named_parameters) {
		const string k = StringUtil::Lower(duckdb_compat::Str(kv.first));
		if (k == "id_col") {
			if (!kv.second.IsNull()) {
				data->id_col = TrimCopy(kv.second.ToString());
			}
		} else if (k == "parent_col") {
			if (!kv.second.IsNull()) {
				data->parent_col = TrimCopy(kv.second.ToString());
			}
		} else if (k == "label_col") {
			if (!kv.second.IsNull()) {
				data->label_col = TrimCopy(kv.second.ToString());
			}
		} else if (k == "desc_col") {
			if (!kv.second.IsNull()) {
				data->desc_col = TrimCopy(kv.second.ToString());
			}
		} else if (k == "row_id_col") {
			if (!kv.second.IsNull()) {
				data->row_id_col = TrimCopy(kv.second.ToString());
			}
		} else if (k == "beam_width") {
			if (kv.second.IsNull()) {
				throw InvalidInputException(DecideMsg(fn_name, "beam_width cannot be NULL"));
			}
			data->beam_width = BigIntValue::Get(kv.second);
			if (data->beam_width < MIN_BEAM_WIDTH || data->beam_width > MAX_BEAM_WIDTH) {
				throw InvalidInputException(DecideMsg(fn_name, "beam_width must be between 1 and 10"));
			}
		} else if (k == "min_confidence") {
			if (kv.second.IsNull()) {
				throw InvalidInputException(DecideMsg(fn_name, "min_confidence cannot be NULL"));
			}
			data->min_confidence = kv.second.GetValue<double>();
			if (!std::isfinite(data->min_confidence) || data->min_confidence < 0.0 || data->min_confidence >= 1.0) {
				throw InvalidInputException(
				    DecideMsg(fn_name, "min_confidence must be in [0.0, 1.0)"));
			}
		} else if (k == "max_depth") {
			if (kv.second.IsNull()) {
				throw InvalidInputException(DecideMsg(fn_name, "max_depth cannot be NULL"));
			}
			data->max_depth = BigIntValue::Get(kv.second);
			if (data->max_depth < MIN_MAX_DEPTH || data->max_depth > MAX_MAX_DEPTH) {
				throw InvalidInputException(DecideMsg(fn_name, "max_depth must be between 1 and 32"));
			}
		} else if (k == "max_rows") {
			if (kv.second.IsNull()) {
				throw InvalidInputException(DecideMsg(fn_name, "max_rows cannot be NULL"));
			}
			data->max_rows = BigIntValue::Get(kv.second);
			if (data->max_rows <= 0) {
				throw InvalidInputException(DecideMsg(fn_name, "max_rows must be > 0", "pass e.g. max_rows := 10000"));
			}
		} else if (k == "model") {
			if (!kv.second.IsNull()) {
				data->model = kv.second.ToString();
				data->model_from_setting = false;
			}
		} else if (k == "local_only") {
			if (!kv.second.IsNull()) {
				data->local_only = BooleanValue::Get(kv.second);
			}
		}
	}

	if (data->model.empty()) {
		data->model = DecideDefaultModel(context);
		data->model_from_setting = true;
	}
	try {
		auto entry = DecideResolveModel(context, fn_name, data->model, data->model_from_setting, data->local_only);
		data->provider = entry.provider;
	} catch (...) {
		// Leave provider empty -> "(unresolved)" for EXPLAIN if resolution is deferred or fails
	}

	// Validate source relation/query & resolve text_col + row_id_col.
	DecideSqlRelation src_rel;
	bool has_src_rel = false;
	ValidateAndResolveRelation(context, data->source_raw, fn_name, "source", data->source_sql, data->source_col_names,
	                           data->source_col_types, src_rel, has_src_rel);

	data->text_col_idx = FindColumnCI(data->source_col_names, data->text_col);
	if (data->text_col_idx == DConstants::INVALID_INDEX) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "text_col '" + data->text_col + "' not found in source columns"));
	}
	data->text_col = data->source_col_names[data->text_col_idx];

	if (data->row_id_col.empty() && has_src_rel) {
		for (const auto &col : src_rel.columns) {
			if (col.is_pk) {
				data->row_id_col = col.name;
				break;
			}
		}
	}
	if (!data->row_id_col.empty()) {
		data->row_id_col_idx = FindColumnCI(data->source_col_names, data->row_id_col);
		if (data->row_id_col_idx == DConstants::INVALID_INDEX) {
			throw InvalidInputException(
			    DecideMsg(fn_name, "row_id_col '" + data->row_id_col + "' not found in source columns"));
		}
		data->row_id_col = data->source_col_names[data->row_id_col_idx];
	}

	// Validate taxonomy_table & auto-discover PK / self-FK / label / description / table comment.
	DecideSqlRelation tax_rel;
	bool has_tax_rel = false;
	ValidateAndResolveRelation(context, data->taxonomy_raw, fn_name, "taxonomy_table", data->taxonomy_sql,
	                           data->tax_col_names, data->tax_col_types, tax_rel, has_tax_rel);

	if (has_tax_rel) {
		data->taxonomy_comment = TrimCopy(tax_rel.comment);
		if (data->id_col.empty()) {
			for (const auto &col : tax_rel.columns) {
				if (col.is_pk) {
					data->id_col = col.name;
					break;
				}
			}
		}
		if (data->parent_col.empty()) {
			const string tax_base = BaseRelationName(tax_rel.name);
			for (const auto &fk : tax_rel.foreign_keys) {
				const string to_base = BaseRelationName(fk.to_relation);
				if ((StringUtil::CIEquals(to_base, tax_base) ||
				     StringUtil::CIEquals(fk.to_relation, tax_rel.qualified_sql)) &&
				    !fk.from_columns.empty()) {
					data->parent_col = fk.from_columns[0];
					break;
				}
			}
		}
	}

	// Fallback column discovery on taxonomy_table.
	if (data->id_col.empty()) {
		for (const char *cand : {"id", "node_id"}) {
			if (FindColumnCI(data->tax_col_names, cand) != DConstants::INVALID_INDEX) {
				data->id_col = cand;
				break;
			}
		}
	}
	if (data->parent_col.empty()) {
		if (FindColumnCI(data->tax_col_names, "parent_id") != DConstants::INVALID_INDEX) {
			data->parent_col = "parent_id";
		}
	}
	if (data->label_col.empty()) {
		for (const char *cand : {"label", "name", "title"}) {
			if (FindColumnCI(data->tax_col_names, cand) != DConstants::INVALID_INDEX) {
				data->label_col = cand;
				break;
			}
		}
	}
	if (data->desc_col.empty()) {
		for (const char *cand : {"description", "desc"}) {
			if (FindColumnCI(data->tax_col_names, cand) != DConstants::INVALID_INDEX) {
				data->desc_col = cand;
				break;
			}
		}
	} else {
		// Explicit desc_col must exist.
		data->desc_col_idx = FindColumnCI(data->tax_col_names, data->desc_col);
		if (data->desc_col_idx == DConstants::INVALID_INDEX) {
			throw InvalidInputException(
			    DecideMsg(fn_name, "desc_col '" + data->desc_col + "' not found in taxonomy_table columns"));
		}
		data->desc_col = data->tax_col_names[data->desc_col_idx];
	}

	if (data->id_col.empty()) {
		throw InvalidInputException(DecideMsg(fn_name, "could not auto-discover id_col on taxonomy_table",
		                                      "pass id_col := '<col>' or add a PRIMARY KEY"));
	}
	data->id_col_idx = FindColumnCI(data->tax_col_names, data->id_col);
	if (data->id_col_idx == DConstants::INVALID_INDEX) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "id_col '" + data->id_col + "' not found in taxonomy_table columns"));
	}
	data->id_col = data->tax_col_names[data->id_col_idx];

	if (data->parent_col.empty()) {
		throw InvalidInputException(DecideMsg(fn_name, "could not auto-discover parent_col on taxonomy_table",
		                                      "pass parent_col := '<col>' or add a self-referencing FOREIGN KEY"));
	}
	data->parent_col_idx = FindColumnCI(data->tax_col_names, data->parent_col);
	if (data->parent_col_idx == DConstants::INVALID_INDEX) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "parent_col '" + data->parent_col + "' not found in taxonomy_table columns"));
	}
	data->parent_col = data->tax_col_names[data->parent_col_idx];

	if (data->label_col.empty()) {
		throw InvalidInputException(DecideMsg(fn_name, "could not auto-discover label_col on taxonomy_table",
		                                      "pass label_col := '<col>'"));
	}
	data->label_col_idx = FindColumnCI(data->tax_col_names, data->label_col);
	if (data->label_col_idx == DConstants::INVALID_INDEX) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "label_col '" + data->label_col + "' not found in taxonomy_table columns"));
	}
	data->label_col = data->tax_col_names[data->label_col_idx];

	if (data->desc_col_idx == DConstants::INVALID_INDEX && !data->desc_col.empty()) {
		data->desc_col_idx = FindColumnCI(data->tax_col_names, data->desc_col);
		if (data->desc_col_idx != DConstants::INVALID_INDEX) {
			data->desc_col = data->tax_col_names[data->desc_col_idx];
		}
	}

	// Output schema (11 columns)
	names.emplace_back("row_id");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("text");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("leaf_id");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("leaf_label");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("path");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("path_ids");
	return_types.emplace_back(LogicalType::LIST(LogicalType::VARCHAR));
	names.emplace_back("confidence");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("level_probs");
	return_types.emplace_back(LogicalType::LIST(LogicalType::DOUBLE));
	names.emplace_back("abstained");
	return_types.emplace_back(LogicalType::BOOLEAN);
	names.emplace_back("runner_up_path");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("runner_up_confidence");
	return_types.emplace_back(LogicalType::DOUBLE);

	return std::move(data);
}

unique_ptr<GlobalTableFunctionState> DecideTaxonomyInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	const auto &bind = input.bind_data->Cast<DecideTaxonomyBindData>();
	auto gstate = make_uniq<DecideTaxonomyGlobalState>();

	if (!context.db) {
		throw InvalidInputException(DecideMsg("decide_classify_tree", "no database instance available"));
	}
	gstate->conn = make_uniq<Connection>(*context.db);

	// Load & validate taxonomy graph first (fail fast on cycles/orphans/duplicates before scanning source).
	gstate->taxonomy = LoadAndValidateTaxonomy(*gstate->conn, bind, "decide_classify_tree");

	// Pin model for this query (respecting local_only & DecideDefaultModel).
	gstate->pinned_model = bind.ResolvePinnedModel(context, "decide_classify_tree");

	const int64_t probe_limit =
	    bind.max_rows < std::numeric_limits<int64_t>::max() ? (bind.max_rows + 1) : bind.max_rows;

	// Bounded preflight count before scoring any rows so max_rows > 2048 fails with 0 model calls
	// and DecideTaxonomyProgress reports against the actual row count.
	const string count_sql = "SELECT count(*) FROM (SELECT 1 FROM (" + bind.source_sql +
	                         ") AS _decide_tax_cnt LIMIT " + std::to_string(probe_limit) + ")";
	auto cnt_res = gstate->conn->Query(count_sql);
	if (!cnt_res || cnt_res->HasError()) {
		const string err = cnt_res ? cnt_res->GetError() : "unknown query error";
		if (err.find("does not exist") != string::npos || err.find("Catalog Error") != string::npos) {
			throw InvalidInputException(DecideMsg(
			    "decide_classify_tree", "failed to read source: " + err,
			    "TEMP tables and uncommitted transaction tables are not visible to a separate read-only scan "
			    "connection; COMMIT or materialize into a non-TEMP table first"));
		}
		throw InvalidInputException(DecideMsg("decide_classify_tree", "failed to read source: " + err));
	}
	int64_t cnt = 0;
	if (auto cnt_chunk = cnt_res->Fetch()) {
		if (cnt_chunk->size() > 0) {
			cnt = cnt_chunk->GetValue(0, 0).GetValue<int64_t>();
		}
	}
	if (cnt > bind.max_rows) {
		throw InvalidInputException(
		    DecideMsg("decide_classify_tree", "source exceeds max_rows (" + std::to_string(bind.max_rows) + ")",
		              "pass max_rows := <N> or filter source with SELECT ... WHERE ..."));
	}
	gstate->total_rows = static_cast<idx_t>(std::max<int64_t>(0, cnt));

	const string exec_sql =
	    "SELECT * FROM (" + bind.source_sql + ") AS _decide_tax_src LIMIT " + std::to_string(probe_limit);
	gstate->query_res = gstate->conn->Query(exec_sql);
	if (!gstate->query_res || gstate->query_res->HasError()) {
		const string err = gstate->query_res ? gstate->query_res->GetError() : "unknown query error";
		if (err.find("does not exist") != string::npos || err.find("Catalog Error") != string::npos) {
			throw InvalidInputException(DecideMsg(
			    "decide_classify_tree", "failed to read source: " + err,
			    "TEMP tables and uncommitted transaction tables are not visible to a separate read-only scan "
			    "connection; COMMIT or materialize into a non-TEMP table first"));
		}
		throw InvalidInputException(DecideMsg("decide_classify_tree", "failed to read source: " + err));
	}

	return std::move(gstate);
}

void DecideTaxonomyScan(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
	const auto &bind = data_p.bind_data->Cast<DecideTaxonomyBindData>();
	auto &gstate = data_p.global_state->Cast<DecideTaxonomyGlobalState>();

	while (gstate.out_offset >= gstate.out_buffer.size() && !gstate.scan_finished.load(std::memory_order_relaxed)) {
		ClassifyNextChunk(context, bind, gstate);
	}
	if (gstate.out_offset >= gstate.out_buffer.size()) {
		output.SetCardinality(0);
		return;
	}

	const idx_t count = std::min<idx_t>(STANDARD_VECTOR_SIZE, gstate.out_buffer.size() - gstate.out_offset);
	for (idx_t i = 0; i < count; i++) {
		const auto &row = gstate.out_buffer[gstate.out_offset + i];
		output.SetValue(0, i, Value(row.row_id));
		output.SetValue(1, i, row.has_text ? Value(row.text) : Value(LogicalType::VARCHAR));
		if (row.has_leaf) {
			output.SetValue(2, i, Value(row.leaf_id));
			output.SetValue(3, i, Value(row.leaf_label));
			output.SetValue(4, i, Value(row.path));
		} else {
			output.SetValue(2, i, Value(LogicalType::VARCHAR));
			output.SetValue(3, i, Value(LogicalType::VARCHAR));
			output.SetValue(4, i, Value(LogicalType::VARCHAR));
		}

		vector<Value> pid_vals;
		pid_vals.reserve(row.path_ids.size());
		for (const auto &pid : row.path_ids) {
			pid_vals.emplace_back(pid);
		}
		output.SetValue(5, i, Value::LIST(LogicalType::VARCHAR, std::move(pid_vals)));
		output.SetValue(6, i, Value::DOUBLE(row.confidence));

		vector<Value> lprob_vals;
		lprob_vals.reserve(row.level_probs.size());
		for (double lp : row.level_probs) {
			lprob_vals.emplace_back(Value::DOUBLE(lp));
		}
		output.SetValue(7, i, Value::LIST(LogicalType::DOUBLE, std::move(lprob_vals)));
		output.SetValue(8, i, Value::BOOLEAN(row.abstained));
		if (row.has_runner_up) {
			output.SetValue(9, i, Value(row.runner_up_path));
			output.SetValue(10, i, Value::DOUBLE(row.runner_up_confidence));
		} else {
			output.SetValue(9, i, Value(LogicalType::VARCHAR));
			output.SetValue(10, i, Value(LogicalType::DOUBLE));
		}
	}
	gstate.out_offset += count;
	output.SetCardinality(count);
}

InsertionOrderPreservingMap<string> DecideTaxonomyToString(TableFunctionToStringInput &input) {
	InsertionOrderPreservingMap<string> result;
	const auto &bind = input.bind_data->Cast<DecideTaxonomyBindData>();
	result["Model"] = bind.model.empty() ? string("(default)") : bind.model;
	result["Provider/Device"] = bind.provider.empty() ? string("(unresolved)") : bind.provider;
	result["Local Only"] = bind.local_only ? string("true") : string("false");
	result["Source"] = bind.source_raw;
	result["Taxonomy"] = bind.taxonomy_raw;
	result["Beam Width"] = std::to_string(bind.beam_width);
	result["Max Depth"] = std::to_string(bind.max_depth);
	result["Plan Calls"] = "0 (deferred to scan)";
	return result;
}

#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
void DecideTaxonomyGetMetrics(TableFunctionGetMetricsInput &input) {
	if (!input.global_state) {
		return;
	}
	const auto &gstate = input.global_state->Cast<DecideTaxonomyGlobalState>();
	PopulateDecideExplainMetrics(input.operator_metrics, gstate.stats.Summary());
}
#endif

double DecideTaxonomyProgress(ClientContext &context, const FunctionData *bind_data,
                              const GlobalTableFunctionState *global_state) {
	(void)context;
	if (!bind_data || !global_state) {
		return -1.0;
	}
	const auto &gstate = global_state->Cast<DecideTaxonomyGlobalState>();
	if (gstate.scan_finished.load(std::memory_order_relaxed)) {
		return 100.0;
	}
	if (gstate.total_rows == 0) {
		return 100.0;
	}
	double pct = (100.0 * static_cast<double>(gstate.rows_scored.load(std::memory_order_relaxed))) /
	             static_cast<double>(gstate.total_rows);
	return std::min(99.0, std::max(0.0, pct));
}

void AddTaxonomyNamedParams(TableFunction &tf) {
	duckdb_compat::AddNamedParameter(tf, "id_col", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "parent_col", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "label_col", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "desc_col", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "row_id_col", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "beam_width", LogicalType::BIGINT);
	duckdb_compat::AddNamedParameter(tf, "min_confidence", LogicalType::DOUBLE);
	duckdb_compat::AddNamedParameter(tf, "max_depth", LogicalType::BIGINT);
	duckdb_compat::AddNamedParameter(tf, "max_rows", LogicalType::BIGINT);
	duckdb_compat::AddNamedParameter(tf, "model", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "local_only", LogicalType::BOOLEAN);
}

void AttachTaxonomyHooks(TableFunction &tf) {
#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
	AttachDecideExplainHooks(tf, DecideTaxonomyToString, DecideTaxonomyGetMetrics, DecideTaxonomyProgress);
#else
	AttachDecideExplainHooks(tf, DecideTaxonomyToString, nullptr, DecideTaxonomyProgress);
#endif
}

} // namespace

void RegisterDecideTaxonomy(ExtensionLoader &loader) {
	const auto V = LogicalType::VARCHAR;
	TableFunctionSet set("anofox_decide_classify_tree");
	TableFunction tf("anofox_decide_classify_tree", {V, V, V}, DECIDE_GUARD(DecideTaxonomyScan),
	                 DECIDE_GUARD(DecideTaxonomyBind), DECIDE_GUARD(DecideTaxonomyInitGlobal));
	AddTaxonomyNamedParams(tf);
	AttachTaxonomyHooks(tf);
	set.AddFunction(std::move(tf));

	auto docs = DecideDocs(
	    "Classify text rows down an arbitrarily deep hierarchical taxonomy table via level-synchronous batched "
	    "beam search with exact conditional path probabilities and early abstention.",
	    "taxonomy",
	    {DecideOverloadDoc{{"source", "text_col", "taxonomy_table"},
	                       {V, V, V},
	                       "SELECT row_id, leaf_id, path, confidence, abstained, runner_up_path "
	                       "FROM decide_classify_tree('SELECT 1 AS id, ''Refund'' AS text', 'text', "
	                       "'SELECT ''r1'' AS node_id, NULL AS parent_id, ''Billing'' AS label', model := 'stub')"}});

	RegisterTableFunctionSetWithAlias(loader, std::move(set), "decide_classify_tree", docs);
}

} // namespace anofox
} // namespace duckdb
