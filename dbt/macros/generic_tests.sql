{#- Small generic tests (no dbt_utils dependency). -#}

{% test unique_combination(model, columns) %}
select {{ columns | join(', ') }}, count(*) as n
from {{ model }}
group by {{ columns | join(', ') }}
having count(*) > 1
{% endtest %}

{#- Rows failing the expression are returned. Optional `condition` restricts the rows checked. -#}
{% test expression_true(model, expression, condition=none) %}
select *
from {{ model }}
where not ({{ expression }})
{% if condition %} and ({{ condition }}) {% endif %}
{% endtest %}
