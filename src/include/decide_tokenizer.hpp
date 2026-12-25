#pragma once

// DecideTokenizer — HF tokenizers BPE port for the Julia-1 tokenizer.
//
// Replicates, for encode(add_special_tokens=false):
//   normalizer Replace(" " -> U+2581), Metaspace pretokenizer (prepend
//   always, split), BPE merge ranks, byte_fallback, added/special token
//   longest-match splitting. fuse_unk and offsets are decode-side concerns
//   and do not affect emitted ids.
//
// A second mode covers ByteLevel BPE tokenizers (pre_tokenizer ByteLevel):
// specials then resolve as [CLS]/[SEP]/[MASK]/[PAD]/[UNK] when the caller
// leaves the default (Gemma-style) content names.
//
// Special ids (cls/sep/mask/pad) resolve by content through added_tokens
// using tokenizer_config.json names. NOTE: the live HF tokenizer reports
// cls=2 (<bos>), NOT the encoder config's cls_token_id=1 — the golden file
// (test/fixtures/julia_tokenizer_golden.json) is authoritative; see
// docs/julia-1-spec.json.

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace anofox {

struct DecideSpecialIds {
	int32_t cls = -1;
	int32_t sep = -1;
	int32_t mask = -1;
	int32_t pad = -1;
	int32_t unk = -1;
	std::string mask_token;
};

//! Qwen's pre-tokenizer (Qwen2 / Qwen3.5, Julia-2): the pieces BPE runs over, in order, covering the whole text. A port of
//!   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> DecideQwenSplit(const std::string &text);

class DecideTokenizer {
public:
	DecideTokenizer() = default;

	//! Load tokenizer.json + resolve specials by content strings.
	//! Throws InvalidInputException naming the file on any schema problem.
	//! Plain stdio on purpose (not DuckDB's FileSystem): tokenizer loading
	//! is context-free so the Catch2 golden tests run without a database.
	//! Production reads go through DecideReadLocalFile + Parse below.
	void Load(const std::string &tokenizer_json_path, const std::string &cls_content = "<bos>",
	          const std::string &sep_content = "<eos>", const std::string &mask_content = "<mask>",
	          const std::string &pad_content = "<pad>", const std::string &unk_content = "<unk>");
	//! Parse already-read bytes (same schema handling as Load; pure).
	void Parse(const std::string &tokenizer_json, const std::string &tokenizer_json_path,
	           const std::string &cls_content = "<bos>", const std::string &sep_content = "<eos>",
	           const std::string &mask_content = "<mask>", const std::string &pad_content = "<pad>",
	           const std::string &unk_content = "<unk>");

	//! Name of the user-facing function that errors from Load/Parse report ("decide" by default).
	void SetFunction(const std::string &name) {
		function_name = name;
	}

	bool Loaded() const {
		return vocab_size > 0;
	}

	const DecideSpecialIds &Specials() const {
		return specials;
	}

	size_t VocabSize() const {
		return vocab_size;
	}

	//! Encode without special tokens (data.sequence only needs this form). `is_interrupted`, when given, is asked between
	//! words and every few thousand steps inside a long one; once it says yes, Encode throws InterruptException.
	std::vector<int32_t> Encode(const std::string &text, const std::function<bool()> &is_interrupted = {}) const;

private:
	class InterruptPoll;
	struct BpeScratch;
	struct MergeTarget {
		int32_t rank;    // lower merges first
		uint32_t merged; // the symbol of left + right
	};
	//! A character that is neither in the vocabulary nor in a merge: it merges with nothing and encodes as <unk>.
	static constexpr uint32_t NO_SYMBOL = UINT32_MAX;
	static uint64_t PairKey(uint32_t left, uint32_t right) {
		return (uint64_t(left) << 32) | uint64_t(right);
	}
	//! Mixes both halves of a PairKey: the standard library's hash of an integer is often the integer itself, and these keys then
	//! pile up in few buckets.
	struct PairHash {
		size_t operator()(uint64_t key) const {
			key = (key ^ (key >> 32)) * 0x9E3779B97F4A7C15ULL;
			return (size_t)(key ^ (key >> 32));
		}
	};
	uint32_t InternSymbol(const std::string &text);
	uint32_t FindSymbol(const std::string &text) const;
	//! Appends the ids of scratch.word (the symbols of one word) to `ids`.
	void BpeEncodeWord(BpeScratch &scratch, InterruptPoll &poll, std::vector<int32_t> &ids) const;

	// Every token of the vocabulary and every string a merge reads or makes has an internal symbol number, so that a merge
	// is a lookup of two integers and builds no string.
	std::unordered_map<std::string, uint32_t> symbols; // UTF-8 encoded strings as in tokenizer.json
	std::vector<int32_t> symbol_ids;                   // symbol -> token id, -1 when it is not in the vocabulary
	std::unordered_map<uint64_t, MergeTarget, PairHash> merges; // PairKey(left, right) -> what they become
	uint32_t byte_symbol[256];                         // byte -> symbol of its token (HF bytes encoder)
	// special content -> id (longest match wins at split time)
	std::vector<std::pair<std::string, int32_t>> specials_by_content;
	bool byte_fallback = true;
	// ByteLevel BPE (ModernBERT/GPT-2 family, e.g. Laya English/typed-decisions):
	// NFC normalizer, GPT-2 pre-tokenizer regex, bytes-to-unicode alphabet,
	// and extraction of ALL added tokens (special or not) before BPE.
	bool qwen_split = false; // byte_level with Qwen's pre-tokenizer
	bool byte_level = false;
	std::vector<std::pair<std::string, int32_t>> added_raw;  // normalized=false, longest first
	std::vector<std::pair<std::string, int32_t>> added_norm; // normalized=true, longest first
	std::vector<int32_t> EncodeByteLevel(const std::string &text, InterruptPoll &poll) const;
	std::vector<int32_t> EncodeSentencePiece(const std::string &text, InterruptPoll &poll) const;
	DecideSpecialIds specials;
	std::string unk_token = "<unk>";
	size_t vocab_size = 0;
	std::string function_name = "decide";
};

} // namespace anofox
} // namespace duckdb
