{#- Deterministic store sample: keep stores whose hash falls in the first pct% buckets.
    Full data on target 'prod' or when store_sample_pct >= 100. -#}
{% macro store_sample(store_col) -%}
  {%- set pct = var('store_sample_pct') | int -%}
  {%- if target.name == 'prod' or pct >= 100 -%}
    true
  {%- else -%}
    (hash({{ store_col }}) % 100) < {{ pct }}
  {%- endif -%}
{%- endmacro %}

{% macro processed(path) -%}
  '{{ var("processed_dir") }}/{{ path }}'
{%- endmacro %}

{% macro reference(path) -%}
  '{{ var("reference_dir") }}/{{ path }}'
{%- endmacro %}

{#- schema names: use the custom schema as-is (staging / main) instead of <target>_<custom>. -#}
{% macro generate_schema_name(custom_schema_name, node) -%}
  {{ custom_schema_name if custom_schema_name else target.schema }}
{%- endmacro %}
