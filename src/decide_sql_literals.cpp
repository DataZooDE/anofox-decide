#include "decide_sql_literals.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <utility>

namespace duckdb {
namespace anofox {

namespace {

struct Span {
	size_t start;
	size_t end;
};

struct Token {
	string text;
	string lower;
	size_t start;
	size_t end;
};

bool IsAsciiSpace(char c) {
	return std::isspace(static_cast<unsigned char>(c)) != 0;
}

bool IsAsciiDigit(char c) {
	return c >= '0' && c <= '9';
}

bool IsAsciiAlpha(char c) {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool IsWordChar(char c) {
	return IsAsciiAlpha(c) || IsAsciiDigit(c) || c == '_';
}

string ToLowerAscii(const string &s) {
	string out = s;
	for (char &c : out) {
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	}
	return out;
}

bool IsLeapYear(int y) {
	return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
}

int DaysInMonth(int y, int m) {
	static const int kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
	if (m < 1 || m > 12) {
		return 0;
	}
	if (m == 2 && IsLeapYear(y)) {
		return 29;
	}
	return kDays[m - 1];
}

// Howard Hinnant's civil-date <-> days-since-1970-01-01 algorithms.
int64_t DaysFromCivil(int y, int m, int d) {
	int64_t yr = static_cast<int64_t>(y) - (m <= 2 ? 1 : 0);
	int64_t era = (yr >= 0 ? yr : yr - 399) / 400;
	int64_t yoe = yr - era * 400;
	int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
	int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
	return era * 146097 + doe - 719468;
}

void CivilFromDays(int64_t z, int &y, int &m, int &d) {
	z += 719468;
	int64_t era = (z >= 0 ? z : z - 146096) / 146097;
	int64_t doe = z - era * 146097;
	int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
	int64_t yr = yoe + era * 400;
	int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
	int64_t mp = (5 * doy + 2) / 153;
	d = static_cast<int>(doy - (153 * mp + 2) / 5 + 1);
	m = static_cast<int>(mp + (mp < 10 ? 3 : -9));
	y = static_cast<int>(yr + (m <= 2 ? 1 : 0));
}

// 0 = Monday .. 6 = Sunday (1970-01-01 was Thursday = 3).
int DayOfWeekIso(int y, int m, int d) {
	int64_t z = DaysFromCivil(y, m, d);
	int dow = static_cast<int>((z + 3) % 7);
	if (dow < 0) {
		dow += 7;
	}
	return dow;
}

void AddDays(int y, int m, int d, int64_t delta, int &oy, int &om, int &od) {
	CivilFromDays(DaysFromCivil(y, m, d) + delta, oy, om, od);
}

void AddMonths(int y, int m, int d, int delta_months, int &oy, int &om, int &od) {
	int total = (y * 12 + (m - 1)) + delta_months;
	int ny = total / 12;
	int nm = total % 12;
	if (nm < 0) {
		nm += 12;
		ny -= 1;
	}
	nm += 1;
	int max_d = DaysInMonth(ny, nm);
	oy = ny;
	om = nm;
	od = d <= max_d ? d : max_d;
}

bool ParseIsoDateAt(const string &s, size_t pos, int &y, int &m, int &d) {
	if (pos + 10 > s.size()) {
		return false;
	}
	for (size_t i = 0; i < 10; ++i) {
		if (i == 4 || i == 7) {
			if (s[pos + i] != '-') {
				return false;
			}
		} else if (!IsAsciiDigit(s[pos + i])) {
			return false;
		}
	}
	if (pos > 0 && IsWordChar(s[pos - 1])) {
		return false;
	}
	if (pos + 10 < s.size() && IsWordChar(s[pos + 10])) {
		return false;
	}
	y = std::stoi(s.substr(pos, 4));
	m = std::stoi(s.substr(pos + 5, 2));
	d = std::stoi(s.substr(pos + 8, 2));
	if (y < 1900 || y > 2100 || m < 1 || m > 12) {
		return false;
	}
	int max_d = DaysInMonth(y, m);
	return d >= 1 && d <= max_d;
}

bool ParseIsoDate(const string &s, int &y, int &m, int &d) {
	return s.size() == 10 && ParseIsoDateAt(s, 0, y, m, d);
}

string FormatIsoDate(int y, int m, int d) {
	char buf[32];
	std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", y, m, d);
	return string(buf);
}

void CurrentUtcDate(int &y, int &m, int &d) {
	std::time_t now = std::time(nullptr);
	std::tm tm_utc {};
#if defined(_WIN32)
	gmtime_s(&tm_utc, &now);
#else
	gmtime_r(&now, &tm_utc);
#endif
	y = tm_utc.tm_year + 1900;
	m = tm_utc.tm_mon + 1;
	d = tm_utc.tm_mday;
}

int ParseMonthName(const string &lower) {
	if (lower == "january" || lower == "jan") return 1;
	if (lower == "february" || lower == "feb") return 2;
	if (lower == "march" || lower == "mar") return 3;
	if (lower == "april" || lower == "apr") return 4;
	if (lower == "may") return 5;
	if (lower == "june" || lower == "jun") return 6;
	if (lower == "july" || lower == "jul") return 7;
	if (lower == "august" || lower == "aug") return 8;
	if (lower == "september" || lower == "sep" || lower == "sept") return 9;
	if (lower == "october" || lower == "oct") return 10;
	if (lower == "november" || lower == "nov") return 11;
	if (lower == "december" || lower == "dec") return 12;
	return 0;
}

bool ParseFourDigitYear(const string &s, int &year) {
	if (s.size() != 4) {
		return false;
	}
	for (char c : s) {
		if (!IsAsciiDigit(c)) {
			return false;
		}
	}
	int y = std::stoi(s);
	if (y < 1900 || y > 2100) {
		return false;
	}
	year = y;
	return true;
}

bool ParsePositiveInt(const string &s, int &val) {
	if (s.empty() || s.size() > 6) {
		return false;
	}
	for (char c : s) {
		if (!IsAsciiDigit(c)) {
			return false;
		}
	}
	val = std::stoi(s);
	return val > 0;
}

bool ParseQuarterToken(const string &lower, int &q) {
	if (lower.size() == 2 && lower[0] == 'q' && lower[1] >= '1' && lower[1] <= '4') {
		q = lower[1] - '0';
		return true;
	}
	return false;
}

bool OverlapsAny(const vector<Span> &spans, size_t start, size_t end) {
	for (const auto &sp : spans) {
		if (start < sp.end && sp.start < end) {
			return true;
		}
	}
	return false;
}

void RecordDateSpan(DecidePromptLiterals &out, vector<Span> &consumed, size_t start, size_t end, const string &from_iso,
                    const string &to_iso, const string &label, const string &raw_match) {
	if (OverlapsAny(consumed, start, end)) {
		return;
	}
	consumed.push_back({start, end});
	out.date_spans.push_back({from_iso, to_iso, label, raw_match});
}

// Tokenize alphanumeric/word runs outside consumed spans.
vector<Token> TokenizeWords(const string &prompt, const vector<Span> &consumed) {
	vector<Token> tokens;
	size_t i = 0;
	while (i < prompt.size()) {
		if (IsWordChar(prompt[i])) {
			size_t start = i;
			while (i < prompt.size() && IsWordChar(prompt[i])) {
				++i;
			}
			if (!OverlapsAny(consumed, start, i)) {
				string text = prompt.substr(start, i - start);
				tokens.push_back({text, ToLowerAscii(text), start, i});
			}
		} else {
			++i;
		}
	}
	return tokens;
}

string GapBetween(const string &prompt, size_t a_end, size_t b_start) {
	if (b_start <= a_end) {
		return "";
	}
	return prompt.substr(a_end, b_start - a_end);
}

bool IsRangeConnectorGap(const string &gap) {
	string trimmed;
	for (char c : gap) {
		if (!IsAsciiSpace(c)) {
			trimmed.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
		}
	}
	return trimmed == "-" || trimmed == ".." || trimmed == "to" || trimmed == "and";
}

bool IsDateAdjacentGap(const string &gap) {
	if (gap.empty()) {
		return false;
	}
	for (char c : gap) {
		if (!IsAsciiSpace(c) && c != '-' && c != '/' && c != ',') {
			return false;
		}
	}
	return true;
}

void ExtractQuotedStrings(const string &prompt, DecidePromptLiterals &out, vector<Span> &consumed) {
	size_t i = 0;
	while (i < prompt.size()) {
		char q = prompt[i];
		if ((q == '"' || (q == '\'' && (i == 0 || !IsWordChar(prompt[i - 1]))))) {
			size_t start = i;
			++i;
			string val;
			bool closed = false;
			while (i < prompt.size()) {
				char c = prompt[i];
				if (c == '\\' && i + 1 < prompt.size()) {
					val.push_back(prompt[i + 1]);
					i += 2;
					continue;
				}
				if (c == q) {
					if (q == '\'' && i + 1 < prompt.size() && prompt[i + 1] == '\'') {
						val.push_back('\'');
						i += 2;
						continue;
					}
					closed = true;
					++i;
					break;
				}
				val.push_back(c);
				++i;
			}
			if (closed && !val.empty()) {
				consumed.push_back({start, i});
				size_t ctx_start = start > 16 ? start - 16 : 0;
				while (ctx_start > 0 && !IsAsciiSpace(prompt[ctx_start - 1])) {
					--ctx_start;
				}
				string snippet = prompt.substr(ctx_start, i - ctx_start);
				out.strings.push_back({val, true, val + " (from \"" + snippet + "\")"});
				continue;
			}
			i = start;
		}
		++i;
	}
}

void ExtractIsoDatesAndRanges(const string &prompt, const string &ref_iso, bool has_ref, DecidePromptLiterals &out,
                              vector<Span> &consumed) {
	struct IsoHit {
		size_t start;
		size_t end;
		int y, m, d;
		string iso;
	};
	vector<IsoHit> hits;
	for (size_t i = 0; i + 10 <= prompt.size(); ++i) {
		if (OverlapsAny(consumed, i, i + 10)) {
			continue;
		}
		int y = 0, m = 0, d = 0;
		if (ParseIsoDateAt(prompt, i, y, m, d)) {
			hits.push_back({i, i + 10, y, m, d, prompt.substr(i, 10)});
			i += 9;
		}
	}

	for (size_t idx = 0; idx < hits.size(); ++idx) {
		const auto &h1 = hits[idx];
		if (OverlapsAny(consumed, h1.start, h1.end)) {
			continue;
		}
		// Check for range with next ISO hit.
		if (idx + 1 < hits.size()) {
			const auto &h2 = hits[idx + 1];
			string gap = GapBetween(prompt, h1.end, h2.start);
			if (IsRangeConnectorGap(gap)) {
				size_t range_start = h1.start;
				// Include leading "from " or "between " if immediately preceding.
				string prefix = ToLowerAscii(prompt.substr(0, h1.start));
				while (!prefix.empty() && IsAsciiSpace(prefix.back())) {
					prefix.pop_back();
				}
				for (const char *kw : {"between", "from"}) {
					size_t kw_len = std::char_traits<char>::length(kw);
					if (prefix.size() >= kw_len &&
					    prefix.compare(prefix.size() - kw_len, kw_len, kw) == 0 &&
					    (prefix.size() == kw_len || !IsWordChar(prefix[prefix.size() - kw_len - 1]))) {
						range_start = prefix.size() - kw_len;
						break;
					}
				}
				string raw = prompt.substr(range_start, h2.end - range_start);
				string from_iso = h1.iso <= h2.iso ? h1.iso : h2.iso;
				string to_iso = h1.iso <= h2.iso ? h2.iso : h1.iso;
				RecordDateSpan(out, consumed, range_start, h2.end, from_iso, to_iso, from_iso + " to " + to_iso, raw);
				++idx;
				continue;
			}
		}

		// Check for "since YYYY-MM-DD".
		string prefix = ToLowerAscii(prompt.substr(0, h1.start));
		while (!prefix.empty() && IsAsciiSpace(prefix.back())) {
			prefix.pop_back();
		}
		if (prefix.size() >= 5 && prefix.compare(prefix.size() - 5, 5, "since") == 0 &&
		    (prefix.size() == 5 || !IsWordChar(prefix[prefix.size() - 6]))) {
			size_t span_start = prefix.size() - 5;
			string raw = prompt.substr(span_start, h1.end - span_start);
			string to_iso = has_ref ? ref_iso : "";
			RecordDateSpan(out, consumed, span_start, h1.end, h1.iso, to_iso, raw, raw);
			continue;
		}

		RecordDateSpan(out, consumed, h1.start, h1.end, h1.iso, h1.iso, h1.iso, h1.iso);
	}
}

void ExtractWordDatePatterns(const string &prompt, int ref_y, int ref_m, int ref_d, const string &ref_iso, bool has_ref,
                             DecidePromptLiterals &out, vector<Span> &consumed) {
	vector<Token> toks = TokenizeWords(prompt, consumed);
	auto is_consumed_tok = [&](size_t idx) {
		return OverlapsAny(consumed, toks[idx].start, toks[idx].end);
	};

	// 1. Month spans: [from|between] Month1 [Year1] (to|and|-|..) Month2 Year2
	for (size_t i = 0; i < toks.size(); ++i) {
		if (is_consumed_tok(i)) continue;
		int m1 = ParseMonthName(toks[i].lower);
		if (m1 == 0) continue;

		size_t j = i + 1;
		int y1 = 0;
		bool has_y1 = false;
		if (j < toks.size() && ParseFourDigitYear(toks[j].text, y1)) {
			has_y1 = true;
			++j;
		}
		if (j + 1 < toks.size() && (toks[j].lower == "to" || toks[j].lower == "and") &&
		    !is_consumed_tok(j) && !is_consumed_tok(j + 1)) {
			int m2 = ParseMonthName(toks[j + 1].lower);
			int y2 = 0;
			if (m2 > 0 && j + 2 < toks.size() && ParseFourDigitYear(toks[j + 2].text, y2) && !is_consumed_tok(j + 2)) {
				if (!has_y1) {
					y1 = (m1 <= m2) ? y2 : (y2 - 1);
				} else if (y1 > y2 || (y1 == y2 && m1 > m2)) {
					std::swap(y1, y2);
					std::swap(m1, m2);
				}
				size_t span_start = toks[i].start;
				if (i > 0 && (toks[i - 1].lower == "from" || toks[i - 1].lower == "between") &&
				    !is_consumed_tok(i - 1)) {
					span_start = toks[i - 1].start;
				}
				size_t span_end = toks[j + 2].end;
				string from_iso = FormatIsoDate(y1, m1, 1);
				string to_iso = FormatIsoDate(y2, m2, DaysInMonth(y2, m2));
				string raw = prompt.substr(span_start, span_end - span_start);
				RecordDateSpan(out, consumed, span_start, span_end, from_iso, to_iso, raw, raw);
				i = j + 2;
				continue;
			}
		}
		// Also handle "March - May 2025" where '-' is punctuation between tokens.
		if (j + 1 < toks.size() && !is_consumed_tok(j) && !is_consumed_tok(j + 1)) {
			string gap = GapBetween(prompt, toks[j - 1].end, toks[j].start);
			if (IsRangeConnectorGap(gap)) {
				int m2 = ParseMonthName(toks[j].lower);
				int y2 = 0;
				if (m2 > 0 && ParseFourDigitYear(toks[j + 1].text, y2)) {
					if (!has_y1) {
						y1 = (m1 <= m2) ? y2 : (y2 - 1);
					} else if (y1 > y2 || (y1 == y2 && m1 > m2)) {
						std::swap(y1, y2);
						std::swap(m1, m2);
					}
					size_t span_start = toks[i].start;
					size_t span_end = toks[j + 1].end;
					string from_iso = FormatIsoDate(y1, m1, 1);
					string to_iso = FormatIsoDate(y2, m2, DaysInMonth(y2, m2));
					string raw = prompt.substr(span_start, span_end - span_start);
					RecordDateSpan(out, consumed, span_start, span_end, from_iso, to_iso, raw, raw);
					i = j + 1;
					continue;
				}
			}
		}
	}

	// 2. Quarters: "Q1 2025", "2025 Q1", "2025-Q1", optionally preceded by "since" / "in" / "for".
	for (size_t i = 0; i + 1 < toks.size(); ++i) {
		if (is_consumed_tok(i) || is_consumed_tok(i + 1)) continue;
		if (!IsDateAdjacentGap(GapBetween(prompt, toks[i].end, toks[i + 1].start))) continue;
		int q = 0;
		int y = 0;
		bool matched = false;
		if (ParseQuarterToken(toks[i].lower, q) && ParseFourDigitYear(toks[i + 1].text, y)) {
			matched = true;
		} else if (ParseFourDigitYear(toks[i].text, y) && ParseQuarterToken(toks[i + 1].lower, q)) {
			matched = true;
		}
		if (matched) {
			int sm = (q - 1) * 3 + 1;
			int em = sm + 2;
			string from_iso = FormatIsoDate(y, sm, 1);
			string to_iso = FormatIsoDate(y, em, DaysInMonth(y, em));
			size_t span_start = toks[i].start;
			size_t span_end = toks[i + 1].end;
			if (i > 0 && toks[i - 1].lower == "since" && !is_consumed_tok(i - 1)) {
				span_start = toks[i - 1].start;
				to_iso = has_ref ? ref_iso : "";
			}
			string raw = prompt.substr(span_start, span_end - span_start);
			RecordDateSpan(out, consumed, span_start, span_end, from_iso, to_iso, raw, raw);
			++i;
		}
	}

	// 3. Single months: "[since|in|for|during] Month Year".
	for (size_t i = 0; i + 1 < toks.size(); ++i) {
		if (is_consumed_tok(i) || is_consumed_tok(i + 1)) continue;
		if (!IsDateAdjacentGap(GapBetween(prompt, toks[i].end, toks[i + 1].start))) continue;
		int m = ParseMonthName(toks[i].lower);
		int y = 0;
		if (m > 0 && ParseFourDigitYear(toks[i + 1].text, y)) {
			size_t span_start = toks[i].start;
			size_t span_end = toks[i + 1].end;
			string from_iso = FormatIsoDate(y, m, 1);
			string to_iso = FormatIsoDate(y, m, DaysInMonth(y, m));
			if (i > 0 && toks[i - 1].lower == "since" && !is_consumed_tok(i - 1)) {
				span_start = toks[i - 1].start;
				to_iso = has_ref ? ref_iso : "";
			}
			string raw = prompt.substr(span_start, span_end - span_start);
			RecordDateSpan(out, consumed, span_start, span_end, from_iso, to_iso, raw, raw);
			++i;
		}
	}

	// 4. Relative windows anchored to ref_y/ref_m/ref_d.
	for (size_t i = 0; i < toks.size(); ++i) {
		if (is_consumed_tok(i)) continue;
		const string &w = toks[i].lower;
		if (w == "today") {
			RecordDateSpan(out, consumed, toks[i].start, toks[i].end, ref_iso, ref_iso, toks[i].text, toks[i].text);
			continue;
		}
		if (w == "yesterday") {
			int y, m, d;
			AddDays(ref_y, ref_m, ref_d, -1, y, m, d);
			string iso = FormatIsoDate(y, m, d);
			RecordDateSpan(out, consumed, toks[i].start, toks[i].end, iso, iso, toks[i].text, toks[i].text);
			continue;
		}
		if (w == "ytd") {
			string from_iso = FormatIsoDate(ref_y, 1, 1);
			RecordDateSpan(out, consumed, toks[i].start, toks[i].end, from_iso, ref_iso, toks[i].text, toks[i].text);
			continue;
		}
		if (w == "year" && i + 2 < toks.size() && toks[i + 1].lower == "to" && toks[i + 2].lower == "date" &&
		    !is_consumed_tok(i + 1) && !is_consumed_tok(i + 2)) {
			string from_iso = FormatIsoDate(ref_y, 1, 1);
			string raw = prompt.substr(toks[i].start, toks[i + 2].end - toks[i].start);
			RecordDateSpan(out, consumed, toks[i].start, toks[i + 2].end, from_iso, ref_iso, raw, raw);
			i += 2;
			continue;
		}
		// "last/past N days/weeks/months/years"
		if ((w == "last" || w == "past") && i + 2 < toks.size() && !is_consumed_tok(i + 1) && !is_consumed_tok(i + 2)) {
			int n = 0;
			const string &unit = toks[i + 2].lower;
			if (ParsePositiveInt(toks[i + 1].text, n)) {
				int fy = ref_y, fm = ref_m, fd = ref_d;
				bool matched = true;
				if (unit == "day" || unit == "days") {
					AddDays(ref_y, ref_m, ref_d, -n, fy, fm, fd);
				} else if (unit == "week" || unit == "weeks") {
					AddDays(ref_y, ref_m, ref_d, -7LL * n, fy, fm, fd);
				} else if (unit == "month" || unit == "months") {
					AddMonths(ref_y, ref_m, ref_d, -n, fy, fm, fd);
				} else if (unit == "year" || unit == "years") {
					AddMonths(ref_y, ref_m, ref_d, -12 * n, fy, fm, fd);
				} else {
					matched = false;
				}
				if (matched) {
					string raw = prompt.substr(toks[i].start, toks[i + 2].end - toks[i].start);
					RecordDateSpan(out, consumed, toks[i].start, toks[i + 2].end, FormatIsoDate(fy, fm, fd), ref_iso,
					               raw, raw);
					i += 2;
					continue;
				}
			}
		}
		// "this/last week/month/quarter/year"
		if ((w == "this" || w == "last") && i + 1 < toks.size() && !is_consumed_tok(i + 1)) {
			const string &unit = toks[i + 1].lower;
			string from_iso, to_iso;
			bool matched = true;
			if (unit == "week") {
				int dow = DayOfWeekIso(ref_y, ref_m, ref_d);
				int sy, sm, sd;
				AddDays(ref_y, ref_m, ref_d, -dow, sy, sm, sd);
				if (w == "this") {
					from_iso = FormatIsoDate(sy, sm, sd);
					to_iso = ref_iso;
				} else {
					int ly, lm, ld, ey, em, ed;
					AddDays(sy, sm, sd, -7, ly, lm, ld);
					AddDays(sy, sm, sd, -1, ey, em, ed);
					from_iso = FormatIsoDate(ly, lm, ld);
					to_iso = FormatIsoDate(ey, em, ed);
				}
			} else if (unit == "month") {
				if (w == "this") {
					from_iso = FormatIsoDate(ref_y, ref_m, 1);
					to_iso = ref_iso;
				} else {
					int ly, lm, ld;
					AddMonths(ref_y, ref_m, 1, -1, ly, lm, ld);
					from_iso = FormatIsoDate(ly, lm, 1);
					to_iso = FormatIsoDate(ly, lm, DaysInMonth(ly, lm));
				}
			} else if (unit == "quarter") {
				int q = (ref_m - 1) / 3; // 0..3
				if (w == "this") {
					from_iso = FormatIsoDate(ref_y, q * 3 + 1, 1);
					to_iso = ref_iso;
				} else {
					int pq = (q == 0) ? 3 : (q - 1);
					int py = (q == 0) ? (ref_y - 1) : ref_y;
					int sm = pq * 3 + 1;
					int em = sm + 2;
					from_iso = FormatIsoDate(py, sm, 1);
					to_iso = FormatIsoDate(py, em, DaysInMonth(py, em));
				}
			} else if (unit == "year") {
				if (w == "this") {
					from_iso = FormatIsoDate(ref_y, 1, 1);
					to_iso = ref_iso;
				} else {
					from_iso = FormatIsoDate(ref_y - 1, 1, 1);
					to_iso = FormatIsoDate(ref_y - 1, 12, 31);
				}
			} else {
				matched = false;
			}
			if (matched) {
				string raw = prompt.substr(toks[i].start, toks[i + 1].end - toks[i].start);
				RecordDateSpan(out, consumed, toks[i].start, toks[i + 1].end, from_iso, to_iso, raw, raw);
				++i;
				continue;
			}
		}
	}

	// 5. Standalone year spans: "(in|for|during|year|fy|since) YYYY".
	for (size_t i = 0; i + 1 < toks.size(); ++i) {
		if (is_consumed_tok(i) || is_consumed_tok(i + 1)) continue;
		const string &kw = toks[i].lower;
		int y = 0;
		if ((kw == "in" || kw == "for" || kw == "during" || kw == "year" || kw == "fy" || kw == "since") &&
		    ParseFourDigitYear(toks[i + 1].text, y)) {
			string from_iso = FormatIsoDate(y, 1, 1);
			string to_iso = (kw == "since") ? (has_ref ? ref_iso : "") : FormatIsoDate(y, 12, 31);
			string raw = prompt.substr(toks[i].start, toks[i + 1].end - toks[i].start);
			RecordDateSpan(out, consumed, toks[i].start, toks[i + 1].end, from_iso, to_iso, raw, raw);
			++i;
		}
	}
}

string DetectSuggestedGrain(const string &prompt, const vector<Span> &consumed) {
	vector<Token> toks = TokenizeWords(prompt, consumed);
	for (size_t i = 0; i < toks.size(); ++i) {
		const string &w = toks[i].lower;
		if (w == "daily") return "day";
		if (w == "weekly") return "week";
		if (w == "monthly") return "month";
		if (w == "quarterly") return "quarter";
		if (w == "yearly" || w == "annual" || w == "annually") return "year";
		if ((w == "per" || w == "by" || w == "each") && i + 1 < toks.size()) {
			const string &u = toks[i + 1].lower;
			if (u == "day") return "day";
			if (u == "week") return "week";
			if (u == "month") return "month";
			if (u == "quarter") return "quarter";
			if (u == "year") return "year";
		}
	}
	return "";
}

bool IsLimitCue(const string &lower_word) {
	return lower_word == "top" || lower_word == "first" || lower_word == "bottom" || lower_word == "limit" ||
	       lower_word == "best" || lower_word == "worst" || lower_word == "highest" || lower_word == "lowest" ||
	       lower_word == "largest" || lower_word == "smallest" || lower_word == "cheapest";
}

bool ParseDecimalAscii(const string &clean, double &out_val) {
	if (clean.empty()) {
		return false;
	}
	size_t idx = 0;
	bool neg = false;
	if (clean[idx] == '-') {
		neg = true;
		++idx;
	}
	if (idx >= clean.size()) {
		return false;
	}
	double int_part = 0.0;
	double frac_part = 0.0;
	double frac_scale = 0.1;
	bool in_frac = false;
	bool seen_digit = false;
	for (; idx < clean.size(); ++idx) {
		char c = clean[idx];
		if (IsAsciiDigit(c)) {
			seen_digit = true;
			int digit = c - '0';
			if (!in_frac) {
				int_part = int_part * 10.0 + digit;
			} else {
				frac_part += digit * frac_scale;
				frac_scale *= 0.1;
			}
		} else if (c == '.' && !in_frac) {
			in_frac = true;
		} else {
			return false;
		}
	}
	if (!seen_digit) {
		return false;
	}
	out_val = int_part + frac_part;
	if (neg) {
		out_val = -out_val;
	}
	return true;
}

void ExtractNumbers(const string &prompt, const vector<Span> &consumed, DecidePromptLiterals &out) {
	size_t i = 0;
	while (i < prompt.size()) {
		size_t start = i;
		if (prompt[i] == '-' && i + 1 < prompt.size() && IsAsciiDigit(prompt[i + 1]) &&
		    (i == 0 || !IsWordChar(prompt[i - 1]))) {
			++i;
		}
		if (!IsAsciiDigit(prompt[i])) {
			i = start + 1;
			continue;
		}
		if (start > 0 && IsWordChar(prompt[start - 1])) {
			while (i < prompt.size() && IsWordChar(prompt[i])) {
				++i;
			}
			continue;
		}
		bool has_dot = false;
		size_t end = i;
		while (end < prompt.size()) {
			char c = prompt[end];
			if (IsAsciiDigit(c)) {
				++end;
			} else if (c == ',' && end + 3 < prompt.size() && IsAsciiDigit(prompt[end + 1]) &&
			           IsAsciiDigit(prompt[end + 2]) && IsAsciiDigit(prompt[end + 3]) &&
			           (end + 4 >= prompt.size() || !IsAsciiDigit(prompt[end + 4]))) {
				end += 4;
			} else if (c == '.' && !has_dot && end + 1 < prompt.size() && IsAsciiDigit(prompt[end + 1])) {
				has_dot = true;
				++end;
			} else {
				break;
			}
		}
		if (end < prompt.size() && IsWordChar(prompt[end])) {
			i = end + 1;
			continue;
		}
		if (OverlapsAny(consumed, start, end)) {
			i = end;
			continue;
		}

		string raw = prompt.substr(start, end - start);
		string clean;
		clean.reserve(raw.size());
		for (char c : raw) {
			if (c != ',') {
				clean.push_back(c);
			}
		}
		double val = 0.0;
		if (!ParseDecimalAscii(clean, val)) {
			i = end;
			continue;
		}

		// Gather up to 2 preceding words (skipping currency/comparison symbols) for limit detection and context_hint.
		auto is_prefix_symbol = [](unsigned char ch) {
			return ch == '$' || ch == '>' || ch == '<' || ch == '=' || ch == '!' || ch == '~' ||
			       ch >= 0x80; // UTF-8 currency symbols like €, £, ¥
		};
		vector<string> prev_words;
		size_t scan = start;
		size_t ctx_start = start;
		for (int w = 0; w < 2 && scan > 0; ++w) {
			while (scan > 0 && (IsAsciiSpace(prompt[scan - 1]) ||
			                    is_prefix_symbol(static_cast<unsigned char>(prompt[scan - 1])))) {
				--scan;
			}
			if (scan == 0) break;
			size_t w_end = scan;
			while (scan > 0 && IsWordChar(prompt[scan - 1])) {
				--scan;
			}
			if (scan == w_end) break;
			prev_words.push_back(prompt.substr(scan, w_end - scan));
			ctx_start = scan;
		}

		bool looks_like_limit = false;
		if (!prev_words.empty() && IsLimitCue(ToLowerAscii(prev_words[0]))) {
			looks_like_limit = true;
		}
		if (prev_words.size() >= 2 && ToLowerAscii(prev_words[1]) == "up" && ToLowerAscii(prev_words[0]) == "to") {
			looks_like_limit = true;
		}
		// Include the exact preceding context (preserving currency/comparison symbols) in context_hint.
		size_t snippet_start_pos = start;
		if (!prev_words.empty()) {
			// If we have 2 words, include 2 words only when it's a 2-word cue or operator; 1 word + symbol is concise.
			size_t one_word_pos = start;
			while (one_word_pos > 0 && (IsAsciiSpace(prompt[one_word_pos - 1]) ||
			                            is_prefix_symbol(static_cast<unsigned char>(prompt[one_word_pos - 1])))) {
				--one_word_pos;
			}
			while (one_word_pos > 0 && IsWordChar(prompt[one_word_pos - 1])) {
				--one_word_pos;
			}
			snippet_start_pos = looks_like_limit && prev_words.size() >= 2 && ToLowerAscii(prev_words[1]) == "up"
			                        ? ctx_start
			                        : one_word_pos;
		}
		string snippet = prompt.substr(snippet_start_pos, end - snippet_start_pos);
		string hint = raw + " (from '" + snippet + "')";
		out.numbers.push_back({raw, val, !has_dot, looks_like_limit, hint, start});
		i = end;
	}
}

bool IsNonEntityStopword(const string &lower) {
	static const char *kStops[] = {
	    "the",      "a",       "an",       "and",     "or",      "of",       "to",      "in",     "for",
	    "by",       "from",    "with",     "on",      "at",      "as",       "is",      "are",    "was",
	    "were",     "over",    "under",    "above",   "below",   "between",  "top",     "first",  "last",
	    "bottom",   "limit",   "show",     "list",    "find",    "get",      "give",    "select", "what",
	    "which",    "how",     "many",     "much",    "total",   "average",  "avg",     "sum",    "count",
	    "min",      "max",     "all",      "each",    "per",     "every",    "daily",   "weekly", "monthly",
	    "quarterly","yearly",  "annual",   "card",    "spend",   "revenue",  "orders",  "invoices","departments",
	    "department","vendor", "vendors",  "channel", "today",   "yesterday","this",    "past",   "ytd",
	    "quarter",  "month",   "year",     "week",    "day",     "since",    "during",  "before", "after",
	};
	for (const char *s : kStops) {
		if (lower == s) {
			return true;
		}
	}
	return ParseMonthName(lower) != 0;
}

bool IsEntityPreposition(const string &lower) {
	return lower == "for" || lower == "in" || lower == "by" || lower == "from" || lower == "named" ||
	       lower == "department" || lower == "vendor" || lower == "category" || lower == "status" ||
	       lower == "customer" || lower == "client" || lower == "region" || lower == "country" ||
	       lower == "product";
}

void ExtractUnquotedEntities(const string &prompt, const vector<Span> &consumed, DecidePromptLiterals &out) {
	vector<Token> toks = TokenizeWords(prompt, consumed);
	for (size_t i = 0; i < toks.size(); ++i) {
		if (!IsEntityPreposition(toks[i].lower) || i + 1 >= toks.size()) {
			continue;
		}
		size_t j = i + 1;
		// Collect 1..3 consecutive capitalized non-stopword tokens.
		string entity;
		size_t ent_end = toks[j].end;
		int count = 0;
		while (j < toks.size() && count < 3) {
			const auto &t = toks[j];
			if (t.text.empty() || !std::isupper(static_cast<unsigned char>(t.text[0])) ||
			    IsNonEntityStopword(t.lower)) {
				break;
			}
			if (count > 0) {
				string gap = GapBetween(prompt, ent_end, t.start);
				if (gap != " ") {
					break;
				}
				entity.push_back(' ');
			}
			entity += t.text;
			ent_end = t.end;
			++count;
			++j;
		}
		if (!entity.empty()) {
			bool dup = false;
			for (const auto &existing : out.strings) {
				if (existing.value == entity) {
					dup = true;
					break;
				}
			}
			if (!dup) {
				string raw_ctx = prompt.substr(toks[i].start, ent_end - toks[i].start);
				out.strings.push_back({entity, false, entity + " (from '" + raw_ctx + "')"});
			}
			i = j - 1;
		}
	}
}

} // namespace

DecidePromptLiterals DecideExtractPromptLiterals(const string &prompt, const string &reference_date_iso) {
	DecidePromptLiterals out;
	if (prompt.empty()) {
		return out;
	}

	int ref_y = 0, ref_m = 0, ref_d = 0;
	bool has_ref = ParseIsoDate(reference_date_iso, ref_y, ref_m, ref_d);
	if (!has_ref) {
		CurrentUtcDate(ref_y, ref_m, ref_d);
	}
	string ref_iso = has_ref ? reference_date_iso : FormatIsoDate(ref_y, ref_m, ref_d);

	vector<Span> consumed;
	ExtractQuotedStrings(prompt, out, consumed);
	ExtractIsoDatesAndRanges(prompt, ref_iso, has_ref, out, consumed);
	ExtractWordDatePatterns(prompt, ref_y, ref_m, ref_d, ref_iso, has_ref, out, consumed);
	out.suggested_grain = DetectSuggestedGrain(prompt, consumed);
	ExtractNumbers(prompt, consumed, out);
	ExtractUnquotedEntities(prompt, consumed, out);

	return out;
}

} // namespace anofox
} // namespace duckdb
