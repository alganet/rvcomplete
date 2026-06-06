<?php

/**
 * Build the canonical SUGGESTION vocabulary (constrained-decoding backbone).
 *
 * This is the single source of truth for "what is the model allowed to suggest
 * as the next chain node", shared by the eval harness, the browser demo, and as
 * a sanity check for the generator. Validity is enforced HERE (a trie/mask over
 * these names), so the fine-tune's only job is ranking.
 *
 * Per cursor position:
 *   builder (after `v::`)  -> every builder method that is a real rule the dev
 *                             would compose, EXCLUDING:
 *                               - terminals (assert/check/isValid/validate/...)
 *                               - fused key-star / property-star forms (keyEmail, propertyX):
 *                                 the CamelCase tail is an external array-key /
 *                                 object-property name, not autocompletable, and
 *                                 a hallucination trap (propertyNotMapped). The
 *                                 bare key/keyOptional/keyExists/keySet/property/
 *                                 propertyOptional/propertyExists wrappers stay.
 *   chain  (after `->`)    -> same policy over chain methods.
 *
 * Output: data/symbols/suggest_vocab.json
 *   { "builder": [...sorted names...], "chain": [...], "excluded_fused": N, "meta": {...} }
 */

declare(strict_types=1);

$root = dirname(__DIR__, 2);
$symbols = json_decode(file_get_contents($root . '/data/symbols/symbols.json'), true);
$decomp = $symbols['decomposition'];
$termStatic = array_flip($symbols['terminal_static']);
$termInstance = array_flip($symbols['terminal_instance']);

// The canonical v3 key/property container validators (docs-enumerated). They take
// the array-key / property-name as an ARGUMENT (keyExists('id')), so they are
// fully autocompletable and always kept. Every OTHER key*/property* method is a
// fused trap (keyEmail, propertyPositive, propertyNotMapped) that embeds an
// external name in the method itself -> excluded as a suggestion target.
$canonicalKeyProp = array_flip([
    'key', 'keyOptional', 'keyExists', 'keySet',
    'property', 'propertyOptional', 'propertyExists',
]);
$isFusedKeyProp = static function (string $m) use ($decomp, $canonicalKeyProp): bool {
    $p = $decomp[$m]['prefix'] ?? null;
    if ($p !== 'key' && $p !== 'property') {
        return false;
    }
    return !isset($canonicalKeyProp[$m]);
};

$excluded = 0;
$filter = static function (array $methods, array $terminals) use ($isFusedKeyProp, &$excluded): array {
    $out = [];
    foreach ($methods as $m) {
        if (isset($terminals[$m])) {
            continue;
        }
        if ($isFusedKeyProp($m)) {
            $excluded++;
            continue;
        }
        $out[] = $m;
    }
    sort($out);
    return array_values(array_unique($out));
};

$builder = $filter($symbols['builder_methods'], $termStatic);
$chain = $filter($symbols['chain_methods'], $termInstance);

$outFile = $root . '/data/symbols/suggest_vocab.json';
file_put_contents($outFile, json_encode([
    'builder' => $builder,
    'chain' => $chain,
    'excluded_fused' => $excluded,
    'meta' => [
        'builder_count' => count($builder),
        'chain_count' => count($chain),
        'source' => 'symbols.json',
        'policy' => 'drop terminals + fused key*/property*; keep bare wrappers and all other rules',
    ],
], JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES) . "\n");

fwrite(STDERR, "Wrote $outFile\n");
fwrite(STDERR, "  builder (::) suggestions: " . count($builder) . "\n");
fwrite(STDERR, "  chain   (->) suggestions: " . count($chain) . "\n");
fwrite(STDERR, "  excluded fused key*/property* (counted w/ dups across vocabs): $excluded\n");
