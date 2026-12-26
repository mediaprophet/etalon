# prism-types

Prism-types contains some types used by both prism and etalon. Prism may be an optional dependency of etalon in the future,
so these can't live in prism. Additionally, prism is a mostly independent crate, so it cannot depend on etalon-types.
For this reason, the types must live in a prism-specific crate but not prism itself. Prism-types serves that purpose.
