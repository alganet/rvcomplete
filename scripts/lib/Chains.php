<?php

/**
 * Chain scanning + FIM splitting — shared by the real-data extractor
 * (Section 2) and the synthetic pipeline (Section 3.3).
 *
 * A "chain" is a fluent Respect\Validation expression rooted at the `v`
 * facade, e.g.  v::intVal()->between(1, 255)->isValid($x)
 *
 * We use PHP's own tokenizer (token_get_all) rather than regex so that
 * nested chains, multiline calls, and string/array arguments are handled
 * exactly as PHP parses them.
 */

declare(strict_types=1);

namespace Rvc;

final class Chains
{
    /** Facade roots that begin a chain. `v` is the alias for ValidatorBuilder. */
    private const ROOTS = ['v', 'Validator', 'ValidatorBuilder'];

    /**
     * Find every fluent chain in a PHP source string.
     *
     * Returns a list of ['chain' => string, 'roots_at' => int[]] where chain
     * is the faithfully-reconstructed source text of the expression. Nested
     * chains (a `v::` inside an argument) are also returned independently, so
     * one snippet yields several training contexts.
     *
     * @return array<int, array{chain:string, line:int}>
     */
    public static function scan(string $php): array
    {
        $tokens = self::tokenize($php);
        $out = [];
        $n = count($tokens);
        for ($i = 0; $i < $n; $i++) {
            $t = $tokens[$i];
            if ($t['id'] === T_STRING && in_array($t['text'], self::ROOTS, true)
                && self::nextSignificant($tokens, $i) !== null
                && $tokens[self::nextSignificant($tokens, $i)]['id'] === T_DOUBLE_COLON) {
                $end = self::consumeChain($tokens, $i);
                if ($end > $i) {
                    $chain = self::join($tokens, $i, $end);
                    $out[] = ['chain' => $chain, 'line' => $t['line']];
                }
            }
        }
        return $out;
    }

    /**
     * Build FIM training examples from a single chain — SINGLE-NODE objective.
     *
     * The autocomplete unit is ONE chain node, delimited by the library's own
     * `::`/`->` structure. At every node boundary (right after `v::` or `->`)
     * the completion target is exactly that one node — `rulename(args)` — and
     * NEVER spans into the next `->` or the rest of the chain. This is what the
     * in-browser experience wants: complete the node at the cursor, not the
     * whole expression.
     *
     * Terminals (isValid/assert/check/validate/evaluate, plus init) are NEVER
     * completion targets — only trailing context — so the model never learns to
     * emit `->assert(...)` as a suggestion.
     *
     * The completion target is the rule IDENTIFIER ONLY — never the argument
     * values. Argument values (`'Wrapper'`, `1`, `255`, …) are context-specific
     * (often test conventions) and must not be predicted; they stay as context.
     * Each rule's args therefore live in the suffix (infill) or are discarded
     * (forward). Per boundary we emit:
     *   - infill_name : middle = identifier; suffix = "(args)…rest"   (FIM, mid-chain)
     *   - forward_name: middle = identifier; suffix = ""              (end-of-input)
     * The forward case is the critical fix: with an empty suffix the target is
     * still just the one identifier, so the model stops instead of running on.
     *
     * Nested validators fall out naturally: in `v::not(v::intType())` the inner
     * `intType` is its own call site and gets its own identifier examples, so
     * argument-position validators are still learned — without baking in values.
     *
     * Partial-identifier type-ahead ("v::al" -> "num") is intentionally NOT
     * manufactured here (no natural sub-word boundary exists in the library);
     * it is handled at inference by vocabulary-constrained decoding.
     *
     * @param array $terminals       method names never to use as a completion target
     * @param array $excludePrefixes  prefixes whose FUSED forms are never targets.
     *        We pass ['key','property']: their __call magic accepts a name
     *        argument, so a hallucinated keyFoo/propertyFoo can resolve to a
     *        property-name check (e.g. propertyNotMapped -> property('NotMapped'))
     *        instead of erroring. Training the model to emit keyEmail/propertyAge
     *        teaches exactly that key<X>/property<X> pattern it then
     *        over-generalizes into arbitrary names. The canonical NESTED form
     *        (v::key('email', v::email())) is taught instead via the bare
     *        key/property node + its inner rule. The other prefixes
     *        (all/nullOr/length/...) require a real rule remainder and so are
     *        self-correcting; they stay.
     * @return array<int, array{prefix:string, middle:string, suffix:string, kind:string, base:?string}>
     */
    public static function fimExamples(string $chain, array $builderMethods, array $chainMethods, array $decomposition, array $terminals = [], array $excludePrefixes = []): array
    {
        $builderSet = array_flip($builderMethods);
        $chainSet = array_flip($chainMethods);
        $termSet = array_flip($terminals);
        $exclSet = array_flip($excludePrefixes);

        $examples = [];
        foreach (self::callSites($chain) as $call) {
            $nameStart = $call['name_start'];
            $nameEnd   = $call['name_end'];   // exclusive (end of method identifier)
            $argsEnd   = $call['args_end'];    // exclusive (after closing paren), or =nameEnd if no parens
            $method    = substr($chain, $nameStart, $nameEnd - $nameStart);

            // Only RULE methods are completion targets; terminals + excluded-prefix
            // fused forms (key*/property*) are context only, never targets.
            $vocab = $call['op'] === '::' ? $builderSet : $chainSet;
            $prefix = $decomposition[$method]['prefix'] ?? null;
            if (!isset($vocab[$method]) || isset($termSet[$method]) || ($prefix !== null && isset($exclSet[$prefix]))) {
                continue;
            }
            $base = $decomposition[$method]['base'] ?? null;

            // The completion target is the node's STRUCTURAL form — name + the paren
            // structure, stopping BEFORE any argument values (which are domain-
            // specific and must never be predicted). Arity is the model's to learn
            // from the library, so it emits the right shape and stops there:
            //   no-arg call  email()              -> middle "email()"  (closed; ->chain)
            //   arg call     length(v::between()) -> middle "length("   (open; cursor lands in args)
            // Determined from the ACTUAL call: empty parens -> closed, args -> open.
            $openParen = strpos($chain, '(', $nameEnd);
            if ($openParen === false) {
                $structEnd = $nameEnd;                 // no parens at all (defensive)
            } else {
                $inner = trim(substr($chain, $openParen + 1, ($argsEnd - 1) - ($openParen + 1)));
                $structEnd = $inner === '' ? $argsEnd : $openParen + 1;
            }
            $middle = substr($chain, $nameStart, $structEnd - $nameStart);

            // infill_name: structural node, with the args/rest still after the cursor.
            $examples[] = [
                'prefix' => substr($chain, 0, $nameStart),
                'middle' => $middle,
                'suffix' => substr($chain, $structEnd),
                'kind'   => 'infill_name',
                'base'   => $base,
            ];
            // forward_name: structural node with NOTHING after (the realistic append case).
            $examples[] = [
                'prefix' => substr($chain, 0, $nameStart),
                'middle' => $middle,
                'suffix' => '',
                'kind'   => 'forward_name',
                'base'   => $base,
            ];
        }

        // Dedup identical (prefix,middle,suffix) triples; drop empty middles.
        $seen = [];
        $uniq = [];
        foreach ($examples as $e) {
            if (trim($e['middle']) === '') {
                continue;
            }
            $k = $e['prefix'] . "\x00" . $e['middle'] . "\x00" . $e['suffix'];
            if (isset($seen[$k])) {
                continue;
            }
            $seen[$k] = true;
            $uniq[] = $e;
        }
        return $uniq;
    }

    private static function mk(string $chain, int $cut, int $midStart, int $midEnd, string $kind, ?string $base): array
    {
        return [
            'prefix' => substr($chain, 0, $cut),
            'middle' => substr($chain, $midStart, $midEnd - $midStart),
            'suffix' => substr($chain, $midEnd),
            'kind'   => $kind,
            'base'   => $base,
        ];
    }

    /**
     * Identify every `::method` / `->method` call site in a chain string.
     * Returns name/args spans (string offsets) for each.
     *
     * @return array<int, array{op:string, name_start:int, name_end:int, args_end:int}>
     */
    public static function callSites(string $chain): array
    {
        $tokens = self::tokenize('<?php ' . $chain);
        $offset = strlen('<?php ');
        // Precompute byte offset of each token by concatenation length.
        $pos = 0;
        $spans = [];
        foreach ($tokens as $t) {
            $spans[] = ['tok' => $t, 'start' => $pos, 'end' => $pos + strlen($t['text'])];
            $pos += strlen($t['text']);
        }
        $sites = [];
        $count = count($spans);
        for ($i = 0; $i < $count; $i++) {
            $id = $spans[$i]['tok']['id'];
            if ($id === T_DOUBLE_COLON || $id === T_OBJECT_OPERATOR || $id === T_NULLSAFE_OBJECT_OPERATOR) {
                $op = $id === T_DOUBLE_COLON ? '::' : '->';
                $j = self::nextSig($spans, $i);
                if ($j === null || $spans[$j]['tok']['id'] !== T_STRING) {
                    continue;
                }
                $nameStart = $spans[$j]['start'] - $offset;
                $nameEnd   = $spans[$j]['end'] - $offset;
                $argsEnd   = $nameEnd;
                // If a '(' follows, find its matching ')'.
                $k = self::nextSig($spans, $j);
                if ($k !== null && $spans[$k]['tok']['text'] === '(') {
                    $depth = 0;
                    for ($m = $k; $m < $count; $m++) {
                        $txt = $spans[$m]['tok']['text'];
                        if ($txt === '(') {
                            $depth++;
                        } elseif ($txt === ')') {
                            $depth--;
                            if ($depth === 0) {
                                $argsEnd = $spans[$m]['end'] - $offset;
                                break;
                            }
                        }
                    }
                }
                $sites[] = ['op' => $op, 'name_start' => $nameStart, 'name_end' => $nameEnd, 'args_end' => $argsEnd];
            }
        }
        return $sites;
    }

    // ---- tokenizer helpers ------------------------------------------------

    /** @return array<int, array{id:int, text:string, line:int}> */
    private static function tokenize(string $php): array
    {
        $raw = token_get_all($php);
        $out = [];
        foreach ($raw as $t) {
            if (is_array($t)) {
                $out[] = ['id' => $t[0], 'text' => $t[1], 'line' => $t[2]];
            } else {
                $out[] = ['id' => -1, 'text' => $t, 'line' => 0];
            }
        }
        return $out;
    }

    private static function nextSignificant(array $tokens, int $i): ?int
    {
        for ($j = $i + 1; $j < count($tokens); $j++) {
            $id = $tokens[$j]['id'];
            if ($id === T_WHITESPACE || $id === T_COMMENT || $id === T_DOC_COMMENT) {
                continue;
            }
            return $j;
        }
        return null;
    }

    private static function nextSig(array $spans, int $i): ?int
    {
        for ($j = $i + 1; $j < count($spans); $j++) {
            $id = $spans[$j]['tok']['id'];
            if ($id === T_WHITESPACE || $id === T_COMMENT || $id === T_DOC_COMMENT) {
                continue;
            }
            return $j;
        }
        return null;
    }

    /**
     * Consume a full chain starting at token $i (the root identifier).
     * Returns the exclusive end token index.
     */
    private static function consumeChain(array $tokens, int $i): int
    {
        $n = count($tokens);
        $j = $i;
        // root
        $j = self::nextSignificant($tokens, $j); // '::'
        if ($j === null || $tokens[$j]['id'] !== T_DOUBLE_COLON) {
            return $i;
        }
        while (true) {
            // expect method name
            $name = self::nextSignificant($tokens, $j);
            if ($name === null || $tokens[$name]['id'] !== T_STRING) {
                return $j + 1;
            }
            $j = $name;
            // optional argument list
            $after = self::nextSignificant($tokens, $j);
            if ($after !== null && $tokens[$after]['text'] === '(') {
                $depth = 0;
                for ($m = $after; $m < $n; $m++) {
                    $txt = $tokens[$m]['text'];
                    if ($txt === '(') {
                        $depth++;
                    } elseif ($txt === ')') {
                        $depth--;
                        if ($depth === 0) {
                            $j = $m;
                            break;
                        }
                    }
                }
            }
            // continue only if `->`/`::` follows
            $cont = self::nextSignificant($tokens, $j);
            if ($cont !== null && in_array($tokens[$cont]['id'], [T_OBJECT_OPERATOR, T_NULLSAFE_OBJECT_OPERATOR, T_DOUBLE_COLON], true)) {
                $j = $cont;
                continue;
            }
            return $j + 1;
        }
    }

    private static function join(array $tokens, int $start, int $endExclusive): string
    {
        $s = '';
        for ($k = $start; $k < $endExclusive && $k < count($tokens); $k++) {
            $s .= $tokens[$k]['text'];
        }
        return $s;
    }

    /**
     * Truncate a chain before its first terminal call so test conventions never
     * leak into training context. `v::intType()->positive()->assert($x)` becomes
     * `v::intType()->positive()`; the trailing `->assert(...)` (and the fixture
     * args / (object) casts / 'Wrapper' placeholders inside it) is dropped.
     *
     * @param array<string,mixed> $terminals  set (array_flip) of terminal method names
     */
    public static function sanitize(string $chain, array $terminals): string
    {
        $cut = null;
        foreach (self::callSites($chain) as $site) {
            $method = substr($chain, $site['name_start'], $site['name_end'] - $site['name_start']);
            if (isset($terminals[$method])) {
                $cut = $site['name_start'];
                break;
            }
        }
        if ($cut === null) {
            return $chain;
        }
        $head = substr($chain, 0, $cut);
        // Drop the operator (-> / :: / ?->) and any whitespace immediately before the terminal.
        $head = preg_replace('/\s*(\?->|->|::)\s*$/', '', $head);
        return rtrim((string) $head);
    }

    /** Collapse insignificant whitespace runs to single spaces (normalized single-line form). */
    public static function normalize(string $chain): string
    {
        $tokens = self::tokenize('<?php ' . $chain);
        $out = '';
        foreach ($tokens as $idx => $t) {
            if ($t['id'] === T_OPEN_TAG) {
                continue;
            }
            if ($t['id'] === T_WHITESPACE) {
                $out .= ' ';
            } else {
                $out .= $t['text'];
            }
        }
        return trim(preg_replace('/\s+/', ' ', $out));
    }
}
