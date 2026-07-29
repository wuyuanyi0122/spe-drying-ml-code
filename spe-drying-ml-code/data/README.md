# Required input schema

The code expects two comma-separated files in this directory.

## `ppcp_recovery_long_curated25.csv`

One row per recovery record. Required columns:

```text
sample_id,time_min,replicate,compound_cn,compound_en,recovery_pct
```

`compound_en` is the grouped validation identifier. The formal analysis expects five drying times per compound, including the prespecified 0- and 10-min pilot nodes.

## `ppcp_descriptor_table_curated25.csv`

One row per compound. Required columns:

```text
compound_en,MW,logP,pKa_primary,water_solubility_mgL,vapor_pressure_Pa,volatility_class,chemical_class
```

An optional `source_note` column is retained in the original analysis but is not a predictive feature.
