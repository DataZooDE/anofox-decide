#include "catch.hpp"
#include "decide_sql_literals.hpp"

#include <clocale>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;

TEST_CASE("ISO dates and ISO ranges are extracted without leaking numbers", "[anofox_decide][decide_sql_literals]") {
	SECTION("single ISO date") {
		auto res = DecideExtractPromptLiterals("Show card spend on 2025-03-01");
		REQUIRE(res.date_spans.size() == 1);
		CHECK(res.date_spans[0].from_iso == "2025-03-01");
		CHECK(res.date_spans[0].to_iso == "2025-03-01");
		CHECK(res.date_spans[0].raw_match == "2025-03-01");
		CHECK(res.numbers.empty());
	}

	SECTION("ISO range with 'to'") {
		auto res = DecideExtractPromptLiterals("Total spend from 2025-03-01 to 2025-05-31");
		REQUIRE(res.date_spans.size() == 1);
		CHECK(res.date_spans[0].from_iso == "2025-03-01");
		CHECK(res.date_spans[0].to_iso == "2025-05-31");
		CHECK(res.numbers.empty());
	}

	SECTION("ISO range with 'between ... and'") {
		auto res = DecideExtractPromptLiterals("Invoices between 2025-01-15 and 2025-02-28");
		REQUIRE(res.date_spans.size() == 1);
		CHECK(res.date_spans[0].from_iso == "2025-01-15");
		CHECK(res.date_spans[0].to_iso == "2025-02-28");
		CHECK(res.numbers.empty());
	}

	SECTION("ISO range with '..'") {
		auto res = DecideExtractPromptLiterals("Orders 2024-12-01..2024-12-31");
		REQUIRE(res.date_spans.size() == 1);
		CHECK(res.date_spans[0].from_iso == "2024-12-01");
		CHECK(res.date_spans[0].to_iso == "2024-12-31");
		CHECK(res.numbers.empty());
	}

	SECTION("invalid ISO calendar date is ignored") {
		auto res = DecideExtractPromptLiterals("Spend on 2025-02-30");
		CHECK(res.date_spans.empty());
	}
}

TEST_CASE("Month spans, single months, and since-expressions", "[anofox_decide][decide_sql_literals]") {
	SECTION("month span 'March to May 2025'") {
		auto res = DecideExtractPromptLiterals("Top 5 departments by total card spend from March to May 2025");
		REQUIRE(res.date_spans.size() == 1);
		CHECK(res.date_spans[0].from_iso == "2025-03-01");
		CHECK(res.date_spans[0].to_iso == "2025-05-31");
		REQUIRE(res.numbers.size() == 1);
		CHECK(res.numbers[0].value == Approx(5.0));
	}

	SECTION("cross-year month span 'December 2024 to February 2025'") {
		auto res = DecideExtractPromptLiterals("Spend from December 2024 to February 2025");
		REQUIRE(res.date_spans.size() == 1);
		CHECK(res.date_spans[0].from_iso == "2024-12-01");
		CHECK(res.date_spans[0].to_iso == "2025-02-28");
		CHECK(res.numbers.empty());
	}

	SECTION("single month including leap-year February") {
		auto res_mar = DecideExtractPromptLiterals("Spend in March 2025");
		REQUIRE(res_mar.date_spans.size() == 1);
		CHECK(res_mar.date_spans[0].from_iso == "2025-03-01");
		CHECK(res_mar.date_spans[0].to_iso == "2025-03-31");

		auto res_feb_leap = DecideExtractPromptLiterals("Spend in Feb 2024");
		REQUIRE(res_feb_leap.date_spans.size() == 1);
		CHECK(res_feb_leap.date_spans[0].from_iso == "2024-02-01");
		CHECK(res_feb_leap.date_spans[0].to_iso == "2024-02-29");
	}

	SECTION("since Jan 2025 anchored to reference_date_iso") {
		auto res = DecideExtractPromptLiterals("Total spend since Jan 2025", "2025-05-15");
		REQUIRE(res.date_spans.size() == 1);
		CHECK(res.date_spans[0].from_iso == "2025-01-01");
		CHECK(res.date_spans[0].to_iso == "2025-05-15");
		CHECK(res.numbers.empty());
	}

	SECTION("since Jan 2025 without reference_date_iso leaves to_iso open") {
		auto res = DecideExtractPromptLiterals("Total spend since Jan 2025");
		REQUIRE(res.date_spans.size() == 1);
		CHECK(res.date_spans[0].from_iso == "2025-01-01");
		CHECK(res.date_spans[0].to_iso.empty());
	}
}

TEST_CASE("Quarters and years", "[anofox_decide][decide_sql_literals]") {
	SECTION("Q1..Q4 2025") {
		auto q1 = DecideExtractPromptLiterals("Spend in Q1 2025");
		REQUIRE(q1.date_spans.size() == 1);
		CHECK(q1.date_spans[0].from_iso == "2025-01-01");
		CHECK(q1.date_spans[0].to_iso == "2025-03-31");
		CHECK(q1.numbers.empty());

		auto q2 = DecideExtractPromptLiterals("Revenue 2025-Q2");
		REQUIRE(q2.date_spans.size() == 1);
		CHECK(q2.date_spans[0].from_iso == "2025-04-01");
		CHECK(q2.date_spans[0].to_iso == "2025-06-30");

		auto q3 = DecideExtractPromptLiterals("Orders q3 2025");
		REQUIRE(q3.date_spans.size() == 1);
		CHECK(q3.date_spans[0].from_iso == "2025-07-01");
		CHECK(q3.date_spans[0].to_iso == "2025-09-30");

		auto q4 = DecideExtractPromptLiterals("Spend Q4 2025");
		REQUIRE(q4.date_spans.size() == 1);
		CHECK(q4.date_spans[0].from_iso == "2025-10-01");
		CHECK(q4.date_spans[0].to_iso == "2025-12-31");
	}

	SECTION("'in 2025' is a year span while 'over 2025' is a number") {
		auto yr = DecideExtractPromptLiterals("Monthly revenue by channel in 2025");
		REQUIRE(yr.date_spans.size() == 1);
		CHECK(yr.date_spans[0].from_iso == "2025-01-01");
		CHECK(yr.date_spans[0].to_iso == "2025-12-31");
		CHECK(yr.numbers.empty());
		CHECK(yr.suggested_grain == "month");

		auto num = DecideExtractPromptLiterals("Invoices over 2025");
		CHECK(num.date_spans.empty());
		REQUIRE(num.numbers.size() == 1);
		CHECK(num.numbers[0].value == Approx(2025.0));
		CHECK_FALSE(num.numbers[0].looks_like_limit);
	}
}

TEST_CASE("Relative date windows anchored to reference_date_iso", "[anofox_decide][decide_sql_literals]") {
	const string ref = "2025-05-15"; // Thursday

	SECTION("today and yesterday") {
		auto t = DecideExtractPromptLiterals("Spend today", ref);
		REQUIRE(t.date_spans.size() == 1);
		CHECK(t.date_spans[0].from_iso == "2025-05-15");
		CHECK(t.date_spans[0].to_iso == "2025-05-15");

		auto y = DecideExtractPromptLiterals("Spend yesterday", ref);
		REQUIRE(y.date_spans.size() == 1);
		CHECK(y.date_spans[0].from_iso == "2025-05-14");
		CHECK(y.date_spans[0].to_iso == "2025-05-14");
	}

	SECTION("last N days / weeks / months") {
		auto d = DecideExtractPromptLiterals("Spend in the last 30 days", ref);
		REQUIRE(d.date_spans.size() == 1);
		CHECK(d.date_spans[0].from_iso == "2025-04-15");
		CHECK(d.date_spans[0].to_iso == "2025-05-15");
		CHECK(d.numbers.empty());

		auto w = DecideExtractPromptLiterals("Orders past 2 weeks", ref);
		REQUIRE(w.date_spans.size() == 1);
		CHECK(w.date_spans[0].from_iso == "2025-05-01");
		CHECK(w.date_spans[0].to_iso == "2025-05-15");
		CHECK(w.numbers.empty());

		auto m = DecideExtractPromptLiterals("Revenue last 3 months", ref);
		REQUIRE(m.date_spans.size() == 1);
		CHECK(m.date_spans[0].from_iso == "2025-02-15");
		CHECK(m.date_spans[0].to_iso == "2025-05-15");
		CHECK(m.numbers.empty());
	}

	SECTION("this/last week, month, quarter, year, ytd") {
		auto tw = DecideExtractPromptLiterals("Spend this week", ref);
		REQUIRE(tw.date_spans.size() == 1);
		CHECK(tw.date_spans[0].from_iso == "2025-05-12");
		CHECK(tw.date_spans[0].to_iso == "2025-05-15");

		auto lw = DecideExtractPromptLiterals("Spend last week", ref);
		REQUIRE(lw.date_spans.size() == 1);
		CHECK(lw.date_spans[0].from_iso == "2025-05-05");
		CHECK(lw.date_spans[0].to_iso == "2025-05-11");

		auto tm = DecideExtractPromptLiterals("Spend this month", ref);
		REQUIRE(tm.date_spans.size() == 1);
		CHECK(tm.date_spans[0].from_iso == "2025-05-01");
		CHECK(tm.date_spans[0].to_iso == "2025-05-15");

		auto lm = DecideExtractPromptLiterals("Spend last month", ref);
		REQUIRE(lm.date_spans.size() == 1);
		CHECK(lm.date_spans[0].from_iso == "2025-04-01");
		CHECK(lm.date_spans[0].to_iso == "2025-04-30");

		auto tq = DecideExtractPromptLiterals("Spend this quarter", ref);
		REQUIRE(tq.date_spans.size() == 1);
		CHECK(tq.date_spans[0].from_iso == "2025-04-01");
		CHECK(tq.date_spans[0].to_iso == "2025-05-15");

		auto lq = DecideExtractPromptLiterals("Spend last quarter", ref);
		REQUIRE(lq.date_spans.size() == 1);
		CHECK(lq.date_spans[0].from_iso == "2025-01-01");
		CHECK(lq.date_spans[0].to_iso == "2025-03-31");

		auto lq_jan = DecideExtractPromptLiterals("Spend last quarter", "2025-01-10");
		REQUIRE(lq_jan.date_spans.size() == 1);
		CHECK(lq_jan.date_spans[0].from_iso == "2024-10-01");
		CHECK(lq_jan.date_spans[0].to_iso == "2024-12-31");

		auto ty = DecideExtractPromptLiterals("Spend this year", ref);
		REQUIRE(ty.date_spans.size() == 1);
		CHECK(ty.date_spans[0].from_iso == "2025-01-01");
		CHECK(ty.date_spans[0].to_iso == "2025-05-15");

		auto ly = DecideExtractPromptLiterals("Spend last year", ref);
		REQUIRE(ly.date_spans.size() == 1);
		CHECK(ly.date_spans[0].from_iso == "2024-01-01");
		CHECK(ly.date_spans[0].to_iso == "2024-12-31");

		auto ytd = DecideExtractPromptLiterals("Total spend ytd", ref);
		REQUIRE(ytd.date_spans.size() == 1);
		CHECK(ytd.date_spans[0].from_iso == "2025-01-01");
		CHECK(ytd.date_spans[0].to_iso == "2025-05-15");
	}
}

TEST_CASE("Multi-number disambiguation and numeric parsing", "[anofox_decide][decide_sql_literals]") {
	SECTION("top 5 vs over 500") {
		auto res = DecideExtractPromptLiterals(
		    "Top 5 departments by total card spend from March to May 2025 over 500");
		REQUIRE(res.date_spans.size() == 1);
		REQUIRE(res.numbers.size() == 2);

		CHECK(res.numbers[0].raw == "5");
		CHECK(res.numbers[0].value == Approx(5.0));
		CHECK(res.numbers[0].is_integer);
		CHECK(res.numbers[0].looks_like_limit);
		CHECK_THAT(res.numbers[0].context_hint, Contains("5"));

		CHECK(res.numbers[1].raw == "500");
		CHECK(res.numbers[1].value == Approx(500.0));
		CHECK(res.numbers[1].is_integer);
		CHECK_FALSE(res.numbers[1].looks_like_limit);
		CHECK_THAT(res.numbers[1].context_hint, Contains("over 500"));
	}

	SECTION("decimals, commas, negative values, and limit cues") {
		auto res = DecideExtractPromptLiterals("First 10 orders over 1,250.75 or delta -12.5");
		REQUIRE(res.numbers.size() == 3);

		CHECK(res.numbers[0].value == Approx(10.0));
		CHECK(res.numbers[0].is_integer);
		CHECK(res.numbers[0].looks_like_limit);

		CHECK(res.numbers[1].raw == "1,250.75");
		CHECK(res.numbers[1].value == Approx(1250.75));
		CHECK_FALSE(res.numbers[1].is_integer);
		CHECK_FALSE(res.numbers[1].looks_like_limit);

		CHECK(res.numbers[2].raw == "-12.5");
		CHECK(res.numbers[2].value == Approx(-12.5));
		CHECK_FALSE(res.numbers[2].is_integer);
	}
}

TEST_CASE("String candidates and suggested time grain", "[anofox_decide][decide_sql_literals]") {
	SECTION("quoted and unquoted entity strings") {
		auto res = DecideExtractPromptLiterals(
		    "Average card spend by vendor per quarter for Engineering and 'Acme Corp'");
		CHECK(res.suggested_grain == "quarter");

		bool found_acme = false;
		bool found_eng = false;
		for (const auto &s : res.strings) {
			if (s.value == "Acme Corp") {
				found_acme = true;
				CHECK(s.was_quoted);
			}
			if (s.value == "Engineering") {
				found_eng = true;
				CHECK_FALSE(s.was_quoted);
			}
		}
		CHECK(found_acme);
		CHECK(found_eng);
	}

	SECTION("grain detection across day/week/month/quarter/year") {
		CHECK(DecideExtractPromptLiterals("Daily spend").suggested_grain == "day");
		CHECK(DecideExtractPromptLiterals("Spend per week").suggested_grain == "week");
		CHECK(DecideExtractPromptLiterals("Monthly revenue").suggested_grain == "month");
		CHECK(DecideExtractPromptLiterals("Quarterly breakdown").suggested_grain == "quarter");
		CHECK(DecideExtractPromptLiterals("Annual totals").suggested_grain == "year");
		CHECK(DecideExtractPromptLiterals("Total spend by vendor").suggested_grain.empty());
	}
}

TEST_CASE("Edge cases: apostrophes, unclosed quotes, currency/operators, punctuation boundaries, and injection safety",
          "[anofox_decide][decide_sql_literals]") {
	SECTION("mid-word apostrophe does not swallow later quoted literal") {
		auto res = DecideExtractPromptLiterals("Bob's spend for 'Acme'");
		REQUIRE(res.strings.size() == 1);
		CHECK(res.strings[0].value == "Acme");
		CHECK(res.strings[0].was_quoted);
	}

	SECTION("unclosed quote does not skip later double-quoted literal") {
		auto res = DecideExtractPromptLiterals("Bob's spend for \"Acme\"");
		REQUIRE(res.strings.size() == 1);
		CHECK(res.strings[0].value == "Acme");
		CHECK(res.strings[0].was_quoted);
	}

	SECTION("SQL-injection-shaped quoted string preserves literal safely") {
		auto res = DecideExtractPromptLiterals("Spend for 'a''; DROP TABLE x; --'");
		REQUIRE(res.strings.size() == 1);
		CHECK(res.strings[0].value == "a'; DROP TABLE x; --");
		CHECK(res.strings[0].was_quoted);
	}

	SECTION("currency symbol and comparison operators preserve preceding context") {
		auto res = DecideExtractPromptLiterals("Top 5 departments by spend over $500 and amount >= 100");
		REQUIRE(res.numbers.size() == 3);
		CHECK(res.numbers[0].looks_like_limit);
		CHECK(res.numbers[1].value == Approx(500.0));
		CHECK_FALSE(res.numbers[1].looks_like_limit);
		CHECK_THAT(res.numbers[1].context_hint, Contains("over"));
		CHECK(res.numbers[2].value == Approx(100.0));
		CHECK_THAT(res.numbers[2].context_hint, Contains(">="));
	}

	SECTION("quarters and months do not merge across sentence/clause punctuation") {
		auto q_sep = DecideExtractPromptLiterals("Spend over 2000; Q1 revenue");
		CHECK(q_sep.date_spans.empty());
		REQUIRE(q_sep.numbers.size() == 1);
		CHECK(q_sep.numbers[0].value == Approx(2000.0));

		auto m_sep = DecideExtractPromptLiterals("Orders in March. 2025 total");
		CHECK(m_sep.date_spans.empty());
		REQUIRE(m_sep.numbers.size() == 1);
		CHECK(m_sep.numbers[0].value == Approx(2025.0));
	}

	SECTION("empty prompt and invalid reference_date_iso") {
		auto empty_res = DecideExtractPromptLiterals("");
		CHECK(empty_res.date_spans.empty());
		CHECK(empty_res.numbers.empty());
		CHECK(empty_res.strings.empty());
		CHECK(empty_res.suggested_grain.empty());

		auto bad_ref = DecideExtractPromptLiterals("Spend in Q1 2025", "not-a-date");
		REQUIRE(bad_ref.date_spans.size() == 1);
		CHECK(bad_ref.date_spans[0].from_iso == "2025-01-01");
		CHECK(bad_ref.date_spans[0].to_iso == "2025-03-31");
	}
}

TEST_CASE("Locale independence, reversed ranges, year bounds, quoted grain, and extra windows",
          "[anofox_decide][decide_sql_literals]") {
	SECTION("decimal parsing is independent of LC_NUMERIC") {
		const char *prev = std::setlocale(LC_NUMERIC, nullptr);
		string saved_locale = prev ? prev : "C";
		// Try common comma-decimal locales if installed; even if not, this verifies no regression.
		if (!std::setlocale(LC_NUMERIC, "de_DE.UTF-8")) {
			std::setlocale(LC_NUMERIC, "fr_FR.UTF-8");
		}
		auto res = DecideExtractPromptLiterals("Orders over 1,250.75 and €500");
		std::setlocale(LC_NUMERIC, saved_locale.c_str());

		REQUIRE(res.numbers.size() == 2);
		CHECK(res.numbers[0].value == Approx(1250.75));
		CHECK_FALSE(res.numbers[0].is_integer);
		CHECK(res.numbers[1].value == Approx(500.0));
		CHECK_THAT(res.numbers[1].context_hint, Contains("€500"));
	}

	SECTION("reversed ISO and month ranges are normalized") {
		auto iso_rev = DecideExtractPromptLiterals("Invoices between 2025-05-31 and 2025-01-15");
		REQUIRE(iso_rev.date_spans.size() == 1);
		CHECK(iso_rev.date_spans[0].from_iso == "2025-01-15");
		CHECK(iso_rev.date_spans[0].to_iso == "2025-05-31");

		auto mon_rev = DecideExtractPromptLiterals("Spend from May 2025 to March 2025");
		REQUIRE(mon_rev.date_spans.size() == 1);
		CHECK(mon_rev.date_spans[0].from_iso == "2025-03-01");
		CHECK(mon_rev.date_spans[0].to_iso == "2025-05-31");
	}

	SECTION("year 0000 is rejected in ISO dates and reference_date_iso") {
		auto z_date = DecideExtractPromptLiterals("Spend on 0000-01-01");
		CHECK(z_date.date_spans.empty());

		auto z_ref = DecideExtractPromptLiterals("Spend last year", "0000-01-01");
		REQUIRE(z_ref.date_spans.size() == 1);
		CHECK(z_ref.date_spans[0].from_iso.size() == 10);
		CHECK(z_ref.date_spans[0].from_iso[0] != '-');
	}

	SECTION("grain words inside quoted literals do not trigger suggested_grain") {
		auto res = DecideExtractPromptLiterals("Show 'monthly' totals");
		CHECK(res.suggested_grain.empty());
		REQUIRE(res.strings.size() == 1);
		CHECK(res.strings[0].value == "monthly");
		CHECK(res.strings[0].was_quoted);
	}

	SECTION("up to N, year to date, and since ISO date") {
		auto upto = DecideExtractPromptLiterals("Show up to 10 vendors");
		REQUIRE(upto.numbers.size() == 1);
		CHECK(upto.numbers[0].value == Approx(10.0));
		CHECK(upto.numbers[0].looks_like_limit);
		CHECK_THAT(upto.numbers[0].context_hint, Contains("up to 10"));

		auto ytd = DecideExtractPromptLiterals("Spend year to date", "2025-05-15");
		REQUIRE(ytd.date_spans.size() == 1);
		CHECK(ytd.date_spans[0].from_iso == "2025-01-01");
		CHECK(ytd.date_spans[0].to_iso == "2025-05-15");

		auto since_iso = DecideExtractPromptLiterals("Orders since 2025-03-01", "2025-05-15");
		REQUIRE(since_iso.date_spans.size() == 1);
		CHECK(since_iso.date_spans[0].from_iso == "2025-03-01");
		CHECK(since_iso.date_spans[0].to_iso == "2025-05-15");
	}
}
