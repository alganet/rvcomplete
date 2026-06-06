<?php

/**
 * Signature-driven argument filler (shared).
 *
 * Produces a plausible, constructible argument list for a validator method from
 * its reflected signature alone (no mined corpus). Used by the eval harness to
 * arg-fill a model's suggested node so the suggestion can be characterize-checked
 * ("does this autocompletion lead to a runnable chain?"). The combinatorial
 * generator has its own richer mined-args version; this is the lean fallback.
 */

declare(strict_types=1);

namespace Rvc;

final class ArgFill
{
    /**
     * @param array<string,mixed> $builderSig  symbols.json 'builder' map
     * @param array<string,mixed> $decomp      symbols.json 'decomposition' map
     */
    public static function forMethod(string $method, array $builderSig, array $decomp, int $depth = 0): string
    {
        $params = $builderSig[$method]['params'] ?? null;
        if ($params === null) {
            // Unknown signature: try the decomposed base's signature (fused forms).
            $base = $decomp[$method]['base'] ?? null;
            if ($base !== null && isset($builderSig[$base]['params'])) {
                $params = $builderSig[$base]['params'];
            } else {
                return '';
            }
        }
        $parts = [];
        $numIdx = 0;
        foreach ($params as $p) {
            if ((!empty($p['has_default']) || !empty($p['optional'])) && empty($p['variadic'])) {
                continue; // arity-min form
            }
            $parts[] = self::forParam($p, $depth, $numIdx);
            if (!empty($p['variadic'])) {
                $parts[] = self::forParam($p, $depth, $numIdx); // 2nd for variadic (>=2)
            }
        }
        return implode(', ', array_filter($parts, static fn ($x) => $x !== ''));
    }

    private static function forParam(array $p, int $depth, int &$numIdx): string
    {
        $type = strtolower(ltrim((string) ($p['type'] ?? 'mixed'), '?'));
        $name = strtolower((string) ($p['name'] ?? ''));
        if (str_contains($type, 'validator')) {
            return $depth >= 1 ? 'v::alwaysValid()' : 'v::intType()';
        }
        if (str_contains($type, 'float')) {
            return (string) (++$numIdx) . '.5';
        }
        if (str_contains($type, 'int') || $type === 'mixed' || str_contains($type, 'number')) {
            return (string) (++$numIdx);
        }
        if (str_contains($type, 'bool')) {
            return 'true';
        }
        if (str_contains($type, 'array') || str_contains($type, 'iterable')) {
            return "['a', 'b']";
        }
        if (str_contains($type, 'callable')) {
            return "'strtolower'";
        }
        if (str_contains($type, 'string')) {
            if (str_contains($name, 'format')) {
                return "'Y-m-d'";
            }
            if (str_contains($name, 'key') || str_contains($name, 'name') || str_contains($name, 'property')) {
                return "'foo'";
            }
            if (str_contains($name, 'unit')) {
                return "'MB'";
            }
            if (str_contains($name, 'type') || str_contains($name, 'set')) {
                return "'years'";
            }
            return "'abc'";
        }
        return (string) (++$numIdx);
    }
}
