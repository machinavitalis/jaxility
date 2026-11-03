# Canonical bytes

The one byte form under every content hash in Jaxility, and the form the
libraries it builds on use for their own handles. A hash is only portable
if two implementations serialise the same value to the same bytes; this
page is that contract. The reference implementation is
`jaxility.manifest.canonical`; the test vectors in
`test/unit/canonical_hash_vectors.json` pin every rule below and are meant
to be copied verbatim into any other implementation.

This is canonical form **version 1**. Any change to it is a breaking
change and bumps the version.

## Value model

A hashed document is built from these values and nothing else:

| Value | Encoded as |
|---|---|
| `null`, `true`, `false` | `null`, `true`, `false` |
| integer (any size) | decimal digits, optional leading `-`; never `.0`, never an exponent |
| float (IEEE 754 binary64) | a JSON **string**, see below |
| string | a JSON string, NFC-normalised, see below |
| bytes | `{"$b16": "<lowercase hex>"}` |
| array (list, tuple) | a JSON array, order preserved |
| object (string keys) | a JSON object, keys sorted |
| numpy array | `{"$nd": {...}}`, see below |

Booleans are not integers. A numpy scalar (`np.float64(1.0)`) is a
scalar, not an array. A Pydantic model is its `model_dump(mode="python")`.
Anything else — a class instance, a set, an enum, a callable — is an
error. In particular **`repr()` of a Python object is never hashed**: a
producer that needs to hash such a value first builds a JSON document from
its fields.

## Encoding

- **UTF-8**, compact: no whitespace outside strings.
- **Object keys** are sorted by Unicode code point of the NFC-normalised
  key, at every depth. Code-point order, not UTF-16 unit order and not any
  locale: `"z"` < `"ﬁ"` (U+FB01) < `"😀"` (U+1F600). A non-string key is an
  error; two keys that are equal after NFC normalisation are an error.
- **Strings** are NFC-normalised first. Only `"`, `\` and U+0000–U+001F are
  escaped: `\"`, `\\`, the short forms `\b \f \n \r \t`, and `\u00xx`
  (lowercase hex) for the other control characters. Everything else,
  including `/`, U+007F, U+2028 and every non-ASCII character, is raw
  UTF-8. A lone surrogate is an error.
- **Floats** are JSON strings holding the shortest decimal that round-trips
  to the same binary64 (CPython `repr`): fixed notation when
  `1e-4 <= |x| < 1e16`, otherwise `d.ddde±XX` with at least two exponent
  digits; an integral value keeps its `.0`; negative zero is `"-0.0"`.
  Examples: `1.5` → `"1.5"`, `100.0` → `"100.0"`, `1e300` → `"1e+300"`,
  `1e-7` → `"1e-07"`, `0.1 + 0.2` → `"0.30000000000000004"`. A float32 is
  widened exactly to binary64 before formatting. **NaN and ±Infinity are
  errors**; a document whose schema needs them declares a field-level
  string form — the convention is the strings `"nan"`, `"inf"`, `"-inf"`
  in a field the schema says is numeric.
- **Bytes** are `{"$b16": "<hex>"}`, lowercase, no separators; an empty
  value is `{"$b16": ""}`.

Why strings for floats: the canonical bytes never depend on a JSON
library's number formatting, and a reader that knows the schema parses
`"1.5"` as easily as `1.5`.

## Numpy arrays

An array is `{"$nd": {"dtype": D, "shape": S, ...}}` where `D` is the
numpy dtype string with little-endian byte order (`"<f8"`, `"<f4"`,
`"<i4"`, `"|b1"`, `"|u1"`, `"<c16"`) and `S` is the shape as a JSON array
of integers (`[]` for a 0-d array). The third key is one of:

- `"values"`: the elements flattened in C (row-major) order, each encoded
  by the scalar rules above. Used when the dtype kind is bool, integer,
  unsigned or float, the array has **at most 64 elements**, and every
  element is finite.
- `"digest"`: the handle (see below) of the array's bytes, C order,
  little-endian. Used for everything else: more than 64 elements, a
  non-finite value anywhere, or a complex dtype.

Large arrays are therefore never inlined, so a document's size is bounded
by its structure, not its data. Object, string, datetime and structured
dtypes are errors. The byte order of the input never matters: a
big-endian array encodes exactly like its little-endian copy.

## Handles

A handle is the string `"<algorithm>:<lowercase hex>"` over the canonical
bytes of a document, with a 32-byte digest:

- `blake3` — BLAKE3, the algorithm of this stack. Every handle a Jaxility
  manifest carries is a BLAKE3 handle.
- `blake2b-256` — `hashlib.blake2b(digest_size=32)`, the sanctioned
  fallback for an implementation that cannot take BLAKE3 as a dependency.
  The bytes under it are identical; only the digest differs, and the
  prefix says which one was used.

The digest inside an array's `"digest"` uses the same algorithm as the
document's handle, so a document's canonical bytes are defined per
algorithm.

## Wrapping inputs that are not JSON

A producer that hashes something other than a JSON value — a model file,
a Python object, a set of parameters — puts each part in a named field of
a JSON object and hashes that object. Fields are never concatenated with
separator bytes, so there is no ambiguity about where one ends and the
next starts, and the document can be printed and inspected. Each such
document carries an explicit version field (`"version": 3`) that its
producer bumps when the document's layout changes.

## Test vectors

`test/unit/canonical_hash_vectors.json` holds 48 input documents with
their canonical bytes and their handle under both algorithms, plus six
inputs that must be rejected. The file is pure ASCII (non-ASCII text is
escaped) so no editor can renormalise it. Inputs use three tags the JSON
grammar cannot spell: `{"$bytes": "<hex>"}` for bytes, `{"$float": "nan"}`
for a non-finite float, and `{"$array": {"dtype", "shape", "values"}}`
for a numpy array. `test/unit/test_canonical_hash_vectors.py` runs them;
an implementation in any language passes the same file.
