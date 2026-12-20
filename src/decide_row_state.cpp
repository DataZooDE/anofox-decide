#include "decide_row_state.hpp"

#include "anofox_function_alias.hpp"
#include "decide_function_docs.hpp"
#include "decide_guard.hpp"
#include "duckdb_compat.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/expression_executor_state.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <cmath>
#include <cstdio>
#include <sstream>
#include <unordered_set>

namespace duckdb {
namespace anofox {

namespace {

constexpr size_t kMaxFieldBytes = 1024;

struct RowStateBindData : public FunctionData {
	vector<string> col_names;

	unique_ptr<FunctionData> Copy() const override {
		auto copy = make_uniq<RowStateBindData>();
		copy->col_names = col_names;
		return std::move(copy);
	}

	bool Equals(const FunctionData &other) const override {
		const auto &o = other.Cast<RowStateBindData>();
		return col_names == o.col_names;
	}
};

vector<string> BuildDeduplicatedColumnNames(const vector<unique_ptr<Expression>> &arguments) {
	vector<string> names;
	names.reserve(arguments.size());
	std::unordered_set<string> used;
	for (idx_t i = 0; i < arguments.size(); ++i) {
		string base = arguments[i] ? ::duckdb_compat::Str(arguments[i]->GetName()) : string();
		if (base.empty()) {
			base = "col_" + std::to_string(i + 1);
		}
		if (used.insert(base).second) {
			names.push_back(std::move(base));
			continue;
		}
		for (idx_t suffix = 2;; ++suffix) {
			string candidate = base + "_" + std::to_string(suffix);
			if (used.insert(candidate).second) {
				names.push_back(std::move(candidate));
				break;
			}
		}
	}
	return names;
}

unique_ptr<FunctionData> BindFromArguments(const vector<unique_ptr<Expression>> &arguments) {
	auto data = make_uniq<RowStateBindData>();
	data->col_names = BuildDeduplicatedColumnNames(arguments);
	return std::move(data);
}

// SFINAE bind adapter supporting both DuckDB 2.0 (BindScalarFunctionInput &) and
// DuckDB 1.5.6 (ClientContext &, ScalarFunction &, vector<unique_ptr<Expression>> &).
template <class FN_T>
struct ScalarBindAdapter;

template <class INPUT>
struct ScalarBindAdapter<unique_ptr<FunctionData> (*)(INPUT &)> {
	static unique_ptr<FunctionData> Call(INPUT &input) {
		return BindFromArguments(input.GetArguments());
	}
};

template <class CTX, class SF, class ARGS>
struct ScalarBindAdapter<unique_ptr<FunctionData> (*)(CTX &, SF &, ARGS &)> {
	static unique_ptr<FunctionData> Call(CTX &context, SF &bound_function, ARGS &arguments) {
		(void)context;
		(void)bound_function;
		return BindFromArguments(arguments);
	}
};

template <class SF = ScalarFunction>
auto SetScalarBind(SF &func, bind_scalar_function_t fn, int) -> decltype(func.SetBindCallback(fn), void()) {
	func.SetBindCallback(fn);
}

template <class SF = ScalarFunction>
auto SetScalarBind(SF &func, bind_scalar_function_t fn, long) -> decltype((func.bind = fn), void()) {
	func.bind = fn;
}

template <class SF = ScalarFunction, class BindFn>
auto MakeVarargsScalarImpl(const char *name, LogicalType ret, scalar_function_t exec, BindFn bind_fn,
                           LogicalType varargs, int)
    -> decltype(std::declval<SF &>().varargs = varargs, SF(name, {}, ret, exec)) {
	SF f(name, {}, std::move(ret), exec);
	f.varargs = std::move(varargs);
	SetScalarBind(f, bind_fn, 0);
	return f;
}

template <class SF = ScalarFunction, class BindFn>
SF MakeVarargsScalarImpl(const char *name, LogicalType ret, scalar_function_t exec, BindFn bind_fn,
                         LogicalType varargs, long) {
	return SF(name, {}, std::move(ret), exec, bind_fn, nullptr, nullptr, std::move(varargs));
}

string TruncateUtf8Clean(const string &s, size_t max_bytes) {
	if (s.size() <= max_bytes) {
		return s;
	}
	size_t cut = max_bytes;
	while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0) == 0x80) {
		--cut;
	}
	if (cut == 0) {
		cut = max_bytes;
	}
	return s.substr(0, cut) + "...";
}

void AppendJsonEscapedString(std::ostringstream &os, const string &raw) {
	const string s = TruncateUtf8Clean(raw, kMaxFieldBytes);
	os.put('"');
	for (unsigned char c : s) {
		switch (c) {
		case '"':
			os << "\\\"";
			break;
		case '\\':
			os << "\\\\";
			break;
		case '\b':
			os << "\\b";
			break;
		case '\f':
			os << "\\f";
			break;
		case '\n':
			os << "\\n";
			break;
		case '\r':
			os << "\\r";
			break;
		case '\t':
			os << "\\t";
			break;
		default:
			if (c < 0x20) {
				char buf[7];
				std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
				os << buf;
			} else {
				os.put(static_cast<char>(c));
			}
			break;
		}
	}
	os.put('"');
}

void AppendJsonValue(std::ostringstream &os, const Value &val) {
	const auto &type = val.type();
	if (type.id() == LogicalTypeId::BOOLEAN) {
		os << (val.GetValue<bool>() ? "true" : "false");
		return;
	}
	if (type.IsNumeric()) {
		if (type.id() == LogicalTypeId::FLOAT) {
			float f = val.GetValue<float>();
			if (!std::isfinite(f)) {
				AppendJsonEscapedString(os, val.ToString());
				return;
			}
		} else if (type.id() == LogicalTypeId::DOUBLE) {
			double d = val.GetValue<double>();
			if (!std::isfinite(d)) {
				AppendJsonEscapedString(os, val.ToString());
				return;
			}
		}
		os << val.ToString();
		return;
	}
	AppendJsonEscapedString(os, val.ToString());
}

template <class EXPR>
auto GetExprBindInfoImpl(const EXPR &expr, int) -> decltype(expr.BindInfo().get()) {
	return expr.BindInfo().get();
}

template <class EXPR>
auto GetExprBindInfoImpl(const EXPR &expr, long) -> decltype((expr.bind_info.get())) {
	return expr.bind_info.get();
}

const FunctionData *GetExprBindInfo(const BoundFunctionExpression &expr) {
	return GetExprBindInfoImpl(expr, 0);
}

void DecideRowStateExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	const idx_t row_count = args.size();
	const idx_t col_count = args.ColumnCount();

	const auto &bound_expr = state.expr.Cast<BoundFunctionExpression>();
	const auto *raw_bind = GetExprBindInfo(bound_expr);
	const RowStateBindData *bind_data = raw_bind ? &raw_bind->Cast<RowStateBindData>() : nullptr;

	vector<UnifiedVectorFormat> formats(col_count);
	for (idx_t c = 0; c < col_count; ++c) {
		args.data[c].ToUnifiedFormat(row_count, formats[c]);
	}

	result.SetVectorType(VectorType::FLAT_VECTOR);
	auto result_data = ::duckdb_compat::FlatData<string_t>(result);
	auto &result_validity = duckdb_compat::MutableValidity(result);

	for (idx_t row = 0; row < row_count; ++row) {
		bool any_non_null = false;
		std::ostringstream os;
		os.put('{');
		for (idx_t c = 0; c < col_count; ++c) {
			const idx_t idx = formats[c].sel->get_index(row);
			if (!formats[c].validity.RowIsValid(idx)) {
				continue;
			}
			const Value val = args.data[c].GetValue(row);
			if (val.IsNull()) {
				continue;
			}
			if (any_non_null) {
				os.put(',');
			}
			any_non_null = true;
			const string col_name =
			    (bind_data && c < bind_data->col_names.size()) ? bind_data->col_names[c] : ("col_" + std::to_string(c + 1));
			AppendJsonEscapedString(os, col_name);
			os.put(':');
			AppendJsonValue(os, val);
		}
		if (!any_non_null) {
			result_validity.SetInvalid(row);
			continue;
		}
		os.put('}');
		result_data[row] = StringVector::AddString(result, os.str());
	}
}

} // namespace

void RegisterDecideRowState(ExtensionLoader &loader) {
	auto func = MakeVarargsScalarImpl("anofox_decide_row_state", LogicalType::VARCHAR,
	                                  DECIDE_GUARD(DecideRowStateExecute),
	                                  &ScalarBindAdapter<bind_scalar_function_t>::Call, LogicalType::ANY, 0);
	duckdb_compat::SetNullHandling(func, FunctionNullHandling::SPECIAL_HANDLING);

	RegisterScalarFunctionWithAlias(
	    loader, std::move(func), "decide_row_state",
	    DecideDocs("Serialize non-NULL arguments for a row into compact JSON {\"col\": val, ...}, deduplicating "
	               "duplicate JOIN column names and truncating string values over 1024 bytes with '...'. Returns NULL "
	               "when all arguments on the row are NULL.",
	               "sql",
	               {{{{"values"}, {LogicalType::ANY}, "SELECT decide_row_state(id, body) FROM tickets;"}}}));
}

} // namespace anofox
} // namespace duckdb
