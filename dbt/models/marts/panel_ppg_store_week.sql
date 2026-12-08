-- Modelling panel. Grain: store x PPG x week, beer modelling-set PPGs, observed weeks only.
-- Gaps are missing, never zero: no rows are created for unobserved weeks.
-- Lag/lead features only look at the adjacent week (week_id -/+ 1); if that week is not observed
-- they are null. weeks_since_last_promo only looks back within the current run of consecutive
-- observed weeks (null if no promo earlier in the run).
-- Coverage: keep series observed in >= var panel_min_coverage of the beer weeks in their active span.
with base as (
    select * from {{ ref('int_ppg_store_week') }}
),

seq as (
    select
        *,
        lag(week_id)  over s  as prev_week_id,
        lag(is_promo) over s  as prev_is_promo,
        lead(week_id) over s  as next_week_id,
        lead(is_promo) over s as next_is_promo
    from base
    window s as (partition by store, ppg_id order by week_id)
),

runs as (
    select
        *,
        sum(case when prev_week_id = week_id - 1 then 0 else 1 end)
            over (partition by store, ppg_id order by week_id rows between unbounded preceding and current row) as run_id
    from seq
),

features as (
    select
        *,
        case when prev_week_id = week_id - 1 then prev_is_promo end      as promo_last_week,
        case when next_week_id = week_id + 1 then next_is_promo end      as promo_next_week,
        week_id - max(case when is_promo then week_id end) over (
            partition by store, ppg_id, run_id order by week_id
            rows between unbounded preceding and 1 preceding)           as weeks_since_last_promo
    from runs
),

series as (
    select
        f.store,
        f.ppg_id,
        min(f.week_id)  as first_week,
        max(f.week_id)  as last_week,
        count(*)        as n_weeks_observed
    from features f
    group by 1, 2
),

coverage as (
    select
        s.*,
        (select count(*) from {{ ref('int_beer_weeks') }} w
          where w.week_id between s.first_week and s.last_week) as n_weeks_in_span
    from series s
)

select
    f.* exclude (prev_week_id, prev_is_promo, next_week_id, next_is_promo),
    c.first_week                                         as series_first_week,
    c.last_week                                          as series_last_week,
    c.n_weeks_observed                                   as series_weeks_observed,
    c.n_weeks_in_span                                    as series_weeks_in_span,
    c.n_weeks_observed / c.n_weeks_in_span               as series_coverage
from features f
join coverage c using (store, ppg_id)
where c.n_weeks_observed >= {{ var('panel_min_coverage') }} * c.n_weeks_in_span
