//! A conservative, text-only presentation of common scientific notation.
//! Never partly rewrite an unsupported expression. Copy and export use the
//! original Markdown, including delimiters, regardless of the display form.

pub(super) fn display(source: &str) -> String {
    let mut chars = source.chars().peekable();
    let mut result = String::with_capacity(source.len());
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                let mut name = String::new();
                while let Some(c) = chars.next_if(|c| c.is_ascii_alphabetic()) {
                    name.push(c);
                }
                if name == "frac" {
                    // Only print fractions with unambiguous atomic operands.
                    let Some(n) = atom(&mut chars) else {
                        return source.into();
                    };
                    let Some(d) = atom(&mut chars) else {
                        return source.into();
                    };
                    let scalar = |s: &str| {
                        s.chars().all(|c| c.is_ascii_digit())
                            || (s.chars().count() == 1 && s.chars().all(char::is_alphabetic))
                    };
                    if !scalar(&n) || !scalar(&d) {
                        return source.into();
                    }
                    result.push_str(&format!("({n}/{d})"));
                } else if let Some(symbol) = symbol(&name) {
                    result.push(symbol);
                } else {
                    return source.into();
                }
            }
            '^' | '_' => {
                let Some(token) = atom(&mut chars) else {
                    return source.into();
                };
                for letter in token.chars() {
                    let Some(mapped) = script(letter, ch == '^') else {
                        return source.into();
                    };
                    result.push(mapped);
                }
            }
            '{' | '}' => return source.into(),
            _ => result.push(ch),
        }
    }
    result
}

fn atom(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<String> {
    let first = chars.next()?;
    if first != '{' {
        return first.is_alphanumeric().then(|| first.to_string());
    }
    let mut token = String::new();
    for ch in chars {
        if ch == '}' {
            return (!token.is_empty()).then_some(token);
        }
        if !(ch.is_alphanumeric() || ch == '+' || ch == '-') {
            return None;
        }
        token.push(ch);
    }
    None
}

fn script(c: char, raised: bool) -> Option<char> {
    let (alphabet, glyphs) = if raised {
        ("0123456789+-in", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁱⁿ")
    } else {
        (
            "0123456789+-aehijklmnoprstuvx",
            "₀₁₂₃₄₅₆₇₈₉₊₋ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ",
        )
    };
    glyphs.chars().nth(alphabet.find(c)?)
}

fn symbol(name: &str) -> Option<char> {
    Some(match name {
        "alpha" => 'α',
        "beta" => 'β',
        "gamma" => 'γ',
        "delta" => 'δ',
        "epsilon" => 'ϵ',
        "varepsilon" => 'ε',
        "zeta" => 'ζ',
        "eta" => 'η',
        "theta" => 'θ',
        "iota" => 'ι',
        "kappa" => 'κ',
        "lambda" => 'λ',
        "mu" => 'μ',
        "nu" => 'ν',
        "xi" => 'ξ',
        "pi" => 'π',
        "rho" => 'ρ',
        "sigma" => 'σ',
        "tau" => 'τ',
        "upsilon" => 'υ',
        "phi" => 'ϕ',
        "varphi" => 'φ',
        "chi" => 'χ',
        "psi" => 'ψ',
        "omega" => 'ω',
        "Gamma" => 'Γ',
        "Delta" => 'Δ',
        "Theta" => 'Θ',
        "Lambda" => 'Λ',
        "Xi" => 'Ξ',
        "Pi" => 'Π',
        "Sigma" => 'Σ',
        "Upsilon" => 'Υ',
        "Phi" => 'Φ',
        "Psi" => 'Ψ',
        "Omega" => 'Ω',
        "cdot" => '·',
        "times" => '×',
        "pm" => '±',
        "approx" => '≈',
        "neq" | "ne" => '≠',
        "geq" | "ge" => '≥',
        "leq" | "le" => '≤',
        "infty" => '∞',
        "propto" => '∝',
        "sum" => '∑',
        "prod" => '∏',
        "int" => '∫',
        "nabla" => '∇',
        "partial" => '∂',
        "to" | "rightarrow" => '→',
        "in" => '∈',
        "forall" => '∀',
        "exists" => '∃',
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legible_scientific_notation_preserves_unknown_tex() {
        assert_eq!(
            display(r"\kappa = \frac{1}{3} C_v v^2 \tau"),
            "κ = (1/3) Cᵥ v² τ"
        );
        assert_eq!(display(r"\Delta T \geq 10^{-2}"), "Δ T ≥ 10⁻²");
        assert_eq!(display("H_2O"), "H₂O");
        for raw in [
            r"\delta \unknown",
            r"x_{\alpha}",
            r"\frac{1}{ab}",
            r"\frac{a+b}{c}",
            r"\frac{b}{c+d}",
            r"\mu^{3",
            "a^",
        ] {
            assert_eq!(display(raw), raw);
        }
    }
}
