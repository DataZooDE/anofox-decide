// DecideTokenizer — HF tokenizers BPE port (Julia-1). See decide_tokenizer.hpp.

#include "decide_tokenizer.hpp"
#include "decide_errors.hpp"

#include "yyjson.hpp"
#include "utf8proc.hpp"
#include "utf8proc_wrapper.hpp"

#include "duckdb/common/exception.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <functional>
#include <queue>
#include <sstream>

namespace duckdb {
namespace anofox {

using namespace duckdb_yyjson; // NOLINT (tabfm_manifest.cpp precedent)

namespace {

//--- UTF-8 -------------------------------------------------------------------

// Decode one codepoint; returns bytes consumed (0 on invalid).
size_t Utf8DecodeOne(const char *s, size_t avail, char32_t &cp) {
	unsigned char c = s[0];
	if (c < 0x80) {
		cp = c;
		return 1;
	}
	size_t need = 0;
	char32_t v = 0;
	if ((c & 0xE0) == 0xC0) {
		need = 2;
		v = c & 0x1F;
	} else if ((c & 0xF0) == 0xE0) {
		need = 3;
		v = c & 0x0F;
	} else if ((c & 0xF8) == 0xF0) {
		need = 4;
		v = c & 0x07;
	} else {
		return 0;
	}
	if (avail < need) {
		return 0;
	}
	for (size_t i = 1; i < need; i++) {
		unsigned char d = s[i];
		if ((d & 0xC0) != 0x80) {
			return 0;
		}
		v = (v << 6) | (d & 0x3F);
	}
	cp = v;
	return need;
}

std::string Utf8EncodeOne(char32_t cp) {
	std::string out;
	if (cp < 0x80) {
		out.push_back((char)cp);
	} else if (cp < 0x800) {
		out.push_back((char)(0xC0 | (cp >> 6)));
		out.push_back((char)(0x80 | (cp & 0x3F)));
	} else if (cp < 0x10000) {
		out.push_back((char)(0xE0 | (cp >> 12)));
		out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
		out.push_back((char)(0x80 | (cp & 0x3F)));
	} else {
		out.push_back((char)(0xF0 | (cp >> 18)));
		out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
		out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
		out.push_back((char)(0x80 | (cp & 0x3F)));
	}
	return out;
}

// SentencePiece-style byte fallback (Gemma/mmBERT vocab): byte b is the
// literal token "<0xXX>", uppercase hex.
void InitByteEncoder(std::string out[256]) {
	static const char *hex = "0123456789ABCDEF";
	for (int b = 0; b < 256; b++) {
		out[b] = std::string("<0x") + hex[b >> 4] + hex[b & 15] + ">";
	}
}

// GPT-2 bytes_to_unicode alphabet (ByteLevel BPE): printable ASCII +
// Latin-1 supplement map to themselves; every other byte maps to U+0100 up.
void InitGpt2ByteEncoder(std::string out[256]) {
	std::vector<int> bs;
	for (int b = 33; b < 127; b++) {
		bs.push_back(b);
	}
	for (int b = 161; b < 173; b++) {
		bs.push_back(b);
	}
	for (int b = 174; b < 256; b++) {
		bs.push_back(b);
	}
	std::vector<int> cs = bs;
	int n = 0;
	for (int b = 0; b < 256; b++) {
		bool in_bs = false;
		for (int x : bs) {
			if (x == b) {
				in_bs = true;
				break;
			}
		}
		if (!in_bs) {
			bs.push_back(b);
			cs.push_back(256 + n);
			n++;
		}
	}
	for (size_t i = 0; i < bs.size(); i++) {
		out[bs[i]] = Utf8EncodeOne((char32_t)cs[i]);
	}
}

// Rust regex \s (Unicode White_Space).
bool IsSpaceCp(char32_t c) {
	return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
	       (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
bool IsLetterCp(char32_t c) {
	auto cat = utf8proc_category((utf8proc_int32_t)c);
	return cat >= UTF8PROC_CATEGORY_LU && cat <= UTF8PROC_CATEGORY_LO;
}
bool IsNumberCp(char32_t c) {
	auto cat = utf8proc_category((utf8proc_int32_t)c);
	return cat >= UTF8PROC_CATEGORY_ND && cat <= UTF8PROC_CATEGORY_NO;
}

bool IsMarkCp(char32_t c) {
	auto cat = utf8proc_category((utf8proc_int32_t)c);
	return cat >= UTF8PROC_CATEGORY_MN && cat <= UTF8PROC_CATEGORY_ME;
}

//! Codepoints of `text` and their byte offsets (plus the end); a malformed byte counts as one codepoint of its value.
void DecodeCodepoints(const std::string &text, std::vector<char32_t> &cps, std::vector<size_t> &off) {
	for (size_t i = 0; i < text.size();) {
		char32_t cp = 0;
		size_t n = Utf8DecodeOne(text.c_str() + i, text.size() - i, cp);
		if (!n) {
			cp = (unsigned char)text[i];
			n = 1;
		}
		cps.push_back(cp);
		off.push_back(i);
		i += n;
	}
	off.push_back(text.size());
}

const char *const kQwenPattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
                                 "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// GPT-2 pre-tokenizer (HF ByteLevel use_regex):
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
std::vector<std::string> Gpt2Split(const std::string &text) {
	std::vector<char32_t> cps;
	std::vector<size_t> off; // byte offset of each codepoint, plus end
	DecodeCodepoints(text, cps, off);
	const size_t n = cps.size();
	std::vector<std::string> out;
	auto emit = [&](size_t from, size_t to) { out.push_back(text.substr(off[from], off[to] - off[from])); };
	size_t i = 0;
	while (i < n) {
		if (cps[i] == '\'') {
			static const char *suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
			bool hit = false;
			for (auto suf : suffixes) {
				size_t len = strlen(suf);
				if (i + len < n + 0 && i + 1 + len <= n) {
					bool ok = true;
					for (size_t k = 0; k < len; k++) {
						if (cps[i + 1 + k] != (char32_t)suf[k]) {
							ok = false;
							break;
						}
					}
					if (ok) {
						emit(i, i + 1 + len);
						i += 1 + len;
						hit = true;
						break;
					}
				}
			}
			if (hit) {
				continue;
			}
		}
		size_t k = (cps[i] == ' ') ? i + 1 : i;
		if (k < n) {
			size_t j = k;
			if (IsLetterCp(cps[k])) {
				while (j < n && IsLetterCp(cps[j])) {
					j++;
				}
			} else if (IsNumberCp(cps[k])) {
				while (j < n && IsNumberCp(cps[j])) {
					j++;
				}
			} else if (!IsSpaceCp(cps[k])) {
				while (j < n && !IsSpaceCp(cps[j]) && !IsLetterCp(cps[j]) && !IsNumberCp(cps[j])) {
					j++;
				}
			}
			if (j > k) {
				emit(i, j);
				i = j;
				continue;
			}
		}
		// Whitespace run: \s+(?!\S) leaves the last space for the next word.
		size_t r = i;
		while (r < n && IsSpaceCp(cps[r])) {
			r++;
		}
		size_t take = (r == n || r - i == 1) ? r : r - 1;
		emit(i, take);
		i = take;
	}
	return out;
}

std::string ToUtf8Str(yyjson_val *v) {
	return std::string(yyjson_get_str(v), yyjson_get_len(v));
}

} // namespace

//! Asks the caller's interrupt callback (if any) and throws when it says yes.
class DecideTokenizer::InterruptPoll {
public:
	explicit InterruptPoll(const std::function<bool()> &is_interrupted_p) : is_interrupted(is_interrupted_p) {
	}
	void Now() const {
		if (is_interrupted && is_interrupted()) {
			throw InterruptException();
		}
	}
	//! For the inner loops: asks on every 4096th call.
	void Tick() {
		if ((++ticks & 4095) == 0) {
			Now();
		}
	}

private:
	const std::function<bool()> &is_interrupted;
	uint32_t ticks = 0;
};

//! The buffers of BpeEncodeWord, reused from word to word.
struct DecideTokenizer::BpeScratch {
	std::vector<uint32_t> word; // in: the symbols of the word
	// The word as a doubly linked list over positions; a merge keeps the left position and takes the right one out.
	std::vector<uint32_t> prev, next;
	std::vector<uint8_t> alive;
	//! Candidate merges, smallest first: rank in the high half, left position in the low half.
	std::priority_queue<uint64_t, std::vector<uint64_t>, std::greater<uint64_t>> heap;
	std::vector<uint32_t> changed;
};

uint32_t DecideTokenizer::InternSymbol(const std::string &text) {
	const auto added = symbols.emplace(text, (uint32_t)symbol_ids.size());
	if (added.second) {
		symbol_ids.push_back(-1);
	}
	return added.first->second;
}

uint32_t DecideTokenizer::FindSymbol(const std::string &text) const {
	const auto it = symbols.find(text);
	return it == symbols.end() ? NO_SYMBOL : it->second;
}

std::vector<std::string> DecideQwenSplit(const std::string &text) {
	std::vector<char32_t> cps;
	std::vector<size_t> off;
	DecodeCodepoints(text, cps, off);
	const size_t n = cps.size();
	std::vector<std::string> out;
	auto newline = [&](size_t i) { return cps[i] == '\r' || cps[i] == '\n'; };
	auto word = [&](size_t i) { return i < n && (IsLetterCp(cps[i]) || IsMarkCp(cps[i])); };
	auto symbol = [&](size_t i) { return i < n && !IsSpaceCp(cps[i]) && !IsLetterCp(cps[i]) && !IsMarkCp(cps[i]) && !IsNumberCp(cps[i]); };
	// the contractions ignore case, and U+017F (long s) is a case variant of s
	auto fold = [&](size_t i) -> char32_t {
		const char32_t c = i < n ? cps[i] : 0;
		return c == 0x17F ? U's' : (c >= 'A' && c <= 'Z') ? c + 32 : c;
	};
	for (size_t i = 0; i < n;) {
		size_t end = i;
		if (cps[i] == '\'') {
			const char32_t a = fold(i + 1), b = fold(i + 2);
			if (a == 's' || a == 't' || a == 'm' || a == 'd') {
				end = i + 2;
			} else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
				end = i + 3;
			}
		}
		if (end == i) { // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
			const bool prefix = !newline(i) && !IsLetterCp(cps[i]) && !IsNumberCp(cps[i]);
			size_t k = prefix && word(i + 1) ? i + 1 : i;
			while (word(k)) {
				k++;
			}
			end = k;
		}
		if (end == i && IsNumberCp(cps[i])) {
			end = i + 1;
		}
		if (end == i) { // " ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
			size_t k = cps[i] == ' ' && symbol(i + 1) ? i + 1 : i;
			if (symbol(k)) {
				while (symbol(k)) {
					k++;
				}
				while (k < n && newline(k)) {
					k++;
				}
				end = k;
			}
		}
		if (end == i) { // white space: up to the last newline of the run, else all but the space before the next word
			size_t run = i, last_newline = n;
			while (run < n && IsSpaceCp(cps[run])) {
				if (newline(run)) {
					last_newline = run;
				}
				run++;
			}
			end = last_newline != n ? last_newline + 1 : (run == n || run - i == 1) ? run : run - 1;
		}
		out.push_back(text.substr(off[i], off[end] - off[i]));
		i = end;
	}
	return out;
}

void DecideTokenizer::Load(const std::string &tokenizer_json_path, const std::string &cls_content,
                           const std::string &sep_content, const std::string &mask_content,
                           const std::string &pad_content, const std::string &unk_content) {
	// Plain stdio on purpose (not DuckDB's FileSystem): tokenizer loading is
	// context-free so the Catch2 golden tests run without a database.
	std::ifstream in(tokenizer_json_path, std::ios::binary);
	if (!in) {
		throw InvalidInputException(DecideMsg(
		    function_name, "tokenizer file not found: '" + tokenizer_json_path + "'",
		    "pass the tokenizer.json that shipped with the model"));
	}
	std::ostringstream ss;
	ss << in.rdbuf();
	Parse(ss.str(), tokenizer_json_path, cls_content, sep_content, mask_content, pad_content, unk_content);
}

void DecideTokenizer::Parse(const std::string &tokenizer_json, const std::string &tokenizer_json_path,
                            const std::string &cls_content, const std::string &sep_content,
                            const std::string &mask_content, const std::string &pad_content,
                            const std::string &unk_content) {
	const std::string &raw = tokenizer_json;
	// "the tokenizer file 'x' <what>. Fix: ..." in the project's error shape.
	auto bad = [&](const std::string &what) {
		return InvalidInputException(DecideMsg(function_name, "the tokenizer file '" + tokenizer_json_path + "' " + what,
		                                       "pass the tokenizer.json of a Julia-1 or Laya checkpoint (the file "
		                                       "named tokenizer.json, not tokenizer_config.json or a vocabulary file)"));
	};
	struct DocFree {
		yyjson_doc *d;
		~DocFree() {
			if (d) {
				yyjson_doc_free(d);
			}
		}
	} doc {yyjson_read(raw.c_str(), raw.size(), 0)};
	if (!doc.d) {
		throw bad("is not valid JSON");
	}
	auto root = yyjson_doc_get_root(doc.d);
	if (!root || !yyjson_is_obj(root)) {
		throw bad("is not a JSON object");
	}
	auto model = yyjson_obj_get(root, "model");
	if (!model || !yyjson_is_obj(model)) {
		throw bad("has no 'model' object");
	}
	auto type_v = yyjson_obj_get(model, "type");
	if (!type_v || !yyjson_is_str(type_v) || ToUtf8Str(type_v) != "BPE") {
		const std::string kind = (type_v && yyjson_is_str(type_v)) ? ToUtf8Str(type_v) : std::string("unknown");
		throw InvalidInputException(DecideMsg(
		    function_name,
		    "the tokenizer file '" + tokenizer_json_path + "' is a " + kind + " tokenizer, but local models need a BPE "
		    "tokenizer (the one Julia-1 and Laya checkpoints ship)",
		    "pass the tokenizer.json of a Julia-1 or Laya checkpoint"));
	}
	symbols.clear();
	symbol_ids.clear();
	merges.clear();
	vocab_size = 0;
	specials_by_content.clear();

	auto vocab_v = yyjson_obj_get(model, "vocab");
	if (!vocab_v || !yyjson_is_obj(vocab_v)) {
		throw bad("has no model.vocab object");
	}
	// Ids index the model's embedding table. Files may leave gaps, but an id far above the number of tokens is a damaged file.
	auto added_v = yyjson_obj_get(root, "added_tokens");
	const uint64_t token_count = yyjson_obj_size(vocab_v) + (yyjson_is_arr(added_v) ? yyjson_arr_size(added_v) : 0);
	const uint64_t max_id = std::min<uint64_t>(std::max<uint64_t>(4 * token_count, 1 << 20), INT32_MAX);
	auto read_id = [&](yyjson_val *v, const std::string &token) {
		if (!yyjson_is_int(v)) {
			throw bad("has a vocabulary entry whose id is not an integer");
		}
		const bool negative = yyjson_is_sint(v) && yyjson_get_sint(v) < 0;
		if (negative || yyjson_get_uint(v) > max_id) {
			throw bad("gives the token '" + token + "' the id " +
			          (negative ? std::to_string(yyjson_get_sint(v)) : std::to_string(yyjson_get_uint(v))) +
			          ", which is out of range (it has " + std::to_string(token_count) + " tokens; ids must be from 0 to " +
			          std::to_string(max_id) + ")");
		}
		return (int32_t)yyjson_get_sint(v);
	};
	symbols.reserve(yyjson_obj_size(vocab_v));
	symbol_ids.reserve(yyjson_obj_size(vocab_v));
	yyjson_obj_iter viter;
	yyjson_obj_iter_init(vocab_v, &viter);
	yyjson_val *vkey;
	while ((vkey = yyjson_obj_iter_next(&viter))) {
		auto vval = yyjson_obj_iter_get_val(vkey);
		const auto token = ToUtf8Str(vkey);
		const auto id = read_id(vval, token);
		symbol_ids[InternSymbol(token)] = id;
	}
	vocab_size = symbol_ids.size();

	auto merges_v = yyjson_obj_get(model, "merges");
	if (merges_v && yyjson_is_arr(merges_v)) {
		yyjson_val *entry;
		yyjson_arr_iter miter;
		yyjson_arr_iter_init(merges_v, &miter);
		int32_t rank = 0;
		merges.reserve(yyjson_arr_size(merges_v));
		while ((entry = yyjson_arr_iter_next(&miter))) {
			// Entries are either "left right" strings or [left, right] pairs.
			std::string left, right;
			if (yyjson_is_str(entry)) {
				std::string s = ToUtf8Str(entry);
				auto sp = s.find(' ');
				if (sp == std::string::npos) {
					throw bad("has a malformed merge entry");
				}
				left = s.substr(0, sp);
				right = s.substr(sp + 1);
			} else if (yyjson_is_arr(entry) && yyjson_arr_size(entry) == 2) {
				yyjson_val *it;
				yyjson_arr_iter piter;
				yyjson_arr_iter_init(entry, &piter);
				it = yyjson_arr_iter_next(&piter);
				if (!it || !yyjson_is_str(it)) {
					throw bad("has a malformed merge pair");
				}
				left = ToUtf8Str(it);
				it = yyjson_arr_iter_next(&piter);
				if (!it || !yyjson_is_str(it)) {
					throw bad("has a malformed merge pair");
				}
				right = ToUtf8Str(it);
			} else {
				throw bad("has a malformed merge entry");
			}
			const auto left_symbol = InternSymbol(left), right_symbol = InternSymbol(right);
			merges[PairKey(left_symbol, right_symbol)] = MergeTarget {rank++, InternSymbol(left + right)};
		}
	}

	auto bf_v = yyjson_obj_get(model, "byte_fallback");
	byte_fallback = !bf_v || !yyjson_is_bool(bf_v) || yyjson_get_bool(bf_v);
	// ByteLevel pre-tokenizer => GPT-2 family (no byte fallback tokens).
	byte_level = false;
	qwen_split = false;
	auto pre_v = yyjson_obj_get(root, "pre_tokenizer");
	if (pre_v && yyjson_is_obj(pre_v)) {
		auto pt = yyjson_obj_get(pre_v, "type");
		byte_level = pt && yyjson_is_str(pt) && ToUtf8Str(pt) == "ByteLevel";
		// Qwen: Sequence[Split(the pattern above), ByteLevel without its own regex]. Any other sequence is not supported.
		auto steps = yyjson_obj_get(pre_v, "pretokenizers");
		if (steps && yyjson_is_arr(steps) && yyjson_arr_size(steps) == 2) {
			auto first = yyjson_arr_get(steps, 0), second = yyjson_arr_get(steps, 1);
			auto pattern = yyjson_obj_get(yyjson_obj_get(first, "pattern"), "Regex");
			auto bytes = yyjson_obj_get(second, "type");
			qwen_split = pattern && yyjson_is_str(pattern) && ToUtf8Str(pattern) == kQwenPattern && bytes && yyjson_is_str(bytes) &&
			             ToUtf8Str(bytes) == "ByteLevel";
			byte_level = byte_level || qwen_split;
		}
	}
	std::string byte_to_token[256];
	if (byte_level) {
		byte_fallback = false;
		InitGpt2ByteEncoder(byte_to_token);
	} else {
		InitByteEncoder(byte_to_token);
	}
	for (int b = 0; b < 256; b++) {
		byte_symbol[b] = FindSymbol(byte_to_token[b]);
	}
	added_raw.clear();
	added_norm.clear();

	if (added_v && yyjson_is_arr(added_v)) {
		yyjson_val *entry;
		yyjson_arr_iter aiter;
		yyjson_arr_iter_init(added_v, &aiter);
		while ((entry = yyjson_arr_iter_next(&aiter))) {
			if (!entry || !yyjson_is_obj(entry)) {
				continue;
			}
			auto id_v = yyjson_obj_get(entry, "id");
			auto content_v = yyjson_obj_get(entry, "content");
			auto special_v = yyjson_obj_get(entry, "special");
			auto normalized_v = yyjson_obj_get(entry, "normalized");
			if (!id_v || !content_v || !yyjson_is_str(content_v)) {
				continue;
			}
			const auto content = ToUtf8Str(content_v);
			const auto id = read_id(id_v, content);
			bool special = special_v && yyjson_is_bool(special_v) && yyjson_get_bool(special_v);
			bool normalized = normalized_v && yyjson_is_bool(normalized_v) && yyjson_get_bool(normalized_v);
			// Only non-normalized specials split the text (HF behavior for
			// special tokens); normalized ones flow through BPE.
			if (special && !normalized) {
				specials_by_content.emplace_back(content, id);
			}
			if (byte_level) {
				// HF extracts every added token (special or not) before
				// pre-tokenization; normalized ones match post-NFC text.
				(normalized ? added_norm : added_raw).emplace_back(content, id);
			}
		}
		std::sort(specials_by_content.begin(), specials_by_content.end(),
		          [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); });
		auto by_len = [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); };
		std::sort(added_raw.begin(), added_raw.end(), by_len);
		std::sort(added_norm.begin(), added_norm.end(), by_len);
	}

	auto resolve = [&](const std::string &content, const char *role) {
		for (auto &kv : specials_by_content) {
			if (kv.first == content) {
				return kv.second;
			}
		}
		const auto symbol = FindSymbol(content);
		if (symbol != NO_SYMBOL && symbol_ids[symbol] >= 0) {
			return symbol_ids[symbol];
		}
		throw bad(std::string("has no '") + content + "' token, which a local model needs as its " + role +
		          " token (this tokenizer belongs to another model family)");
	};
	// ByteLevel tokenizers name their specials [CLS]/[SEP]/...: swap in
	// those names when the caller kept the Gemma-style defaults.
	if (qwen_split) { // no classifier tokens: the prompt is plain text, and <|endoftext|> pads
		specials.cls = specials.sep = specials.mask = specials.pad = specials.unk = resolve("<|endoftext|>", "pad");
		specials.mask_token = "";
		return;
	}
	const bool gemma_defaults = cls_content == "<bos>" && sep_content == "<eos>" && mask_content == "<mask>" &&
	                            pad_content == "<pad>" && unk_content == "<unk>";
	const std::string cls_n = (byte_level && gemma_defaults) ? "[CLS]" : cls_content;
	const std::string sep_n = (byte_level && gemma_defaults) ? "[SEP]" : sep_content;
	const std::string mask_n = (byte_level && gemma_defaults) ? "[MASK]" : mask_content;
	const std::string pad_n = (byte_level && gemma_defaults) ? "[PAD]" : pad_content;
	const std::string unk_n = (byte_level && gemma_defaults) ? "[UNK]" : unk_content;
	unk_token = unk_n;
	specials.cls = resolve(cls_n, "cls");
	specials.sep = resolve(sep_n, "sep");
	specials.mask = resolve(mask_n, "mask");
	specials.pad = resolve(pad_n, "pad");
	specials.unk = resolve(unk_n, "unk");
	specials.mask_token = mask_n;
}

// Greedy lowest-rank merges, O(n log n) in the length of the word: the merge of lowest rank is applied to all its occurrences, left to
// right without overlap, before the pairs this creates are considered.
void DecideTokenizer::BpeEncodeWord(BpeScratch &scratch, InterruptPoll &poll, std::vector<int32_t> &ids) const {
	auto &word = scratch.word;
	auto &prev = scratch.prev;
	auto &next = scratch.next;
	auto &alive = scratch.alive;
	auto &heap = scratch.heap;
	auto &changed = scratch.changed;
	const auto n = (uint32_t)word.size(); // also "no neighbour" in prev and next
	prev.resize(n);
	next.resize(n);
	alive.assign(n, 1);
	for (uint32_t i = 0; i < n; i++) {
		prev[i] = i == 0 ? n : i - 1;
		next[i] = i + 1;
	}
	// the merge of the symbol at `at` with its right neighbour, or null
	auto merge_at = [&](uint32_t at) -> const MergeTarget * {
		if (next[at] == n) {
			return nullptr;
		}
		const auto it = merges.find(PairKey(word[at], word[next[at]]));
		return it == merges.end() ? nullptr : &it->second;
	};
	auto push = [&](uint32_t at) {
		if (const auto *merge = merge_at(at)) {
			heap.push((uint64_t(merge->rank) << 32) | at);
		}
	};
	for (uint32_t i = 0; i < n; i++) {
		push(i);
	}
	while (!heap.empty()) {
		const auto rank = (int32_t)(heap.top() >> 32);
		changed.clear();
		while (!heap.empty() && (int32_t)(heap.top() >> 32) == rank) {
			const auto at = (uint32_t)heap.top();
			heap.pop();
			poll.Tick();
			const auto *merge = alive[at] ? merge_at(at) : nullptr;
			if (!merge || merge->rank != rank) {
				continue; // a neighbour was merged away since this candidate was pushed
			}
			const auto right = next[at];
			word[at] = merge->merged;
			alive[right] = 0;
			next[at] = next[right];
			if (next[at] != n) {
				prev[next[at]] = at;
			}
			if (prev[at] != n) {
				changed.push_back(prev[at]);
			}
			changed.push_back(at);
		}
		for (const auto at : changed) {
			if (alive[at]) {
				push(at);
			}
		}
	}
	for (uint32_t i = 0; i < n; i = next[i]) {
		const auto id = word[i] == NO_SYMBOL ? -1 : symbol_ids[word[i]];
		ids.push_back(id >= 0 ? id : specials.unk);
	}
}

std::vector<int32_t> DecideTokenizer::EncodeByteLevel(const std::string &text, InterruptPoll &poll) const {
	std::vector<int32_t> ids;
	BpeScratch scratch;
	// Leftmost-longest split of `s` on `tokens`; plain spans go to `plain`.
	auto split = [&poll](const std::string &s, const std::vector<std::pair<std::string, int32_t>> &tokens,
	                const std::function<void(const std::string &)> &plain,
	                const std::function<void(int32_t)> &token) {
		std::string span;
		size_t pos = 0;
		while (pos < s.size()) {
			poll.Tick();
			size_t best_len = 0;
			int32_t best_id = 0;
			for (auto &kv : tokens) {
				if (kv.first.size() > best_len && s.compare(pos, kv.first.size(), kv.first) == 0) {
					best_len = kv.first.size();
					best_id = kv.second;
				}
			}
			if (best_len > 0) {
				if (!span.empty()) {
					plain(span);
					span.clear();
				}
				token(best_id);
				pos += best_len;
			} else {
				span.push_back(s[pos++]);
			}
		}
		if (!span.empty()) {
			plain(span);
		}
	};
	auto encode_plain = [&](const std::string &seg) {
		for (auto &piece : qwen_split ? DecideQwenSplit(seg) : Gpt2Split(seg)) {
			poll.Now();
			scratch.word.clear();
			for (unsigned char b : piece) {
				scratch.word.push_back(byte_symbol[b]);
			}
			BpeEncodeWord(scratch, poll, ids);
		}
	};
	auto normalize_and_split = [&](const std::string &seg) {
		std::string norm = seg;
		if (Utf8Proc::IsValid(seg.c_str(), seg.size())) {
			auto *n = Utf8Proc::Normalize(seg.c_str(), seg.size()); // NFC
			if (n) {
				norm = n;
				free(n);
			}
		}
		split(norm, added_norm, encode_plain, [&](int32_t id) { ids.push_back(id); });
	};
	split(text, added_raw, normalize_and_split, [&](int32_t id) { ids.push_back(id); });
	return ids;
}

std::vector<int32_t> DecideTokenizer::Encode(const std::string &text, const std::function<bool()> &is_interrupted) const {
	InterruptPoll poll(is_interrupted);
	return byte_level ? EncodeByteLevel(text, poll) : EncodeSentencePiece(text, poll);
}

std::vector<int32_t> DecideTokenizer::EncodeSentencePiece(const std::string &text, InterruptPoll &poll) const {
	static const std::string kWordBoundary = "\xe2\x96\x81"; // U+2581
	std::vector<int32_t> ids;
	BpeScratch scratch;
	// 1. Longest-match split on special tokens (never normalized/BPE'd).
	// 2. Normalizer Replace(" " -> U+2581) on the remaining spans.
	// 3. Metaspace split (prepend always): pieces keep their leading U+2581.
	// 4. BPE per piece over Unicode characters.
	size_t pos = 0;
	std::string span;
	auto flush_span = [&]() {
		if (span.empty()) {
			return;
		}
		std::string norm;
		for (size_t i = 0; i < span.size();) {
			if (span[i] == ' ') {
				norm += kWordBoundary;
				i++;
			} else {
				norm.push_back(span[i]);
				i++;
			}
		}
		// Metaspace prepend_scheme=always: the text starts with a boundary so
		// the first piece keeps its leading U+2581 (HF emits "▁A", not "A").
		if (norm.compare(0, kWordBoundary.size(), kWordBoundary) != 0) {
			norm = kWordBoundary + norm;
		}
		// Split into metaspace pieces.
		std::vector<std::string> pieces;
		std::string cur;
		bool first = true;
		for (size_t i = 0; i < norm.size();) {
			bool boundary = norm.compare(i, kWordBoundary.size(), kWordBoundary) == 0;
			if (boundary && !first) {
				pieces.push_back(cur);
				cur.clear();
			}
			size_t step = boundary ? kWordBoundary.size() : 1;
			// Advance by whole UTF-8 characters for non-boundary bytes.
			if (!boundary) {
				char32_t cp = 0;
				size_t n = Utf8DecodeOne(norm.c_str() + i, norm.size() - i, cp);
				step = n ? n : 1;
			}
			cur.append(norm, i, step);
			i += step;
			first = false;
		}
		if (!cur.empty()) {
			pieces.push_back(cur);
		}
		for (auto &piece : pieces) {
			poll.Now();
			// Piece -> the symbols of its Unicode characters; one the vocabulary lacks becomes its byte tokens (HF BPE byte fallback).
			scratch.word.clear();
			for (size_t i = 0; i < piece.size();) {
				char32_t cp = 0;
				size_t n = Utf8DecodeOne(piece.c_str() + i, piece.size() - i, cp);
				if (!n) {
					n = 1;
				}
				const auto symbol = FindSymbol(piece.substr(i, n));
				if (!byte_fallback || (symbol != NO_SYMBOL && symbol_ids[symbol] >= 0)) {
					scratch.word.push_back(symbol);
				} else {
					for (size_t b = i; b < i + n; b++) {
						scratch.word.push_back(byte_symbol[(unsigned char)piece[b]]);
					}
				}
				i += n;
			}
			BpeEncodeWord(scratch, poll, ids);
		}
		span.clear();
	};
	while (pos < text.size()) {
		poll.Tick();
		size_t best_len = 0;
		int32_t best_id = 0;
		for (auto &kv : specials_by_content) {
			if (kv.first.size() > best_len && text.compare(pos, kv.first.size(), kv.first) == 0) {
				best_len = kv.first.size();
				best_id = kv.second;
			}
		}
		if (best_len > 0) {
			flush_span();
			ids.push_back(best_id);
			pos += best_len;
		} else {
			span.push_back(text[pos]);
			pos++;
		}
	}
	flush_span();
	return ids;
}

} // namespace anofox
} // namespace duckdb
