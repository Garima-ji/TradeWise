-- Top-3 cross-family rivals per focal PPG (chain-level, fixed identity so coefficients are pairwise):
-- other focal PPGs of a DIFFERENT brand family that are observed in >= 90% of the focal PPG's panel
-- store-weeks (co-occurrence share), ranked by co-occurrence share in 5-point bands (shares are ~0.97-1.00
-- for almost every pair, so finer ranking is noise), then same pack size first, then revenue.
-- Rationale: see reports/phase4/README.md ("Cross-price restriction").
with focal as (
    select distinct p.store, p.ppg_id, p.week_id, m.brand_family
    from {{ ref('panel_ppg_store_week') }} p join {{ ref('ppg_modelling_set') }} m using (ppg_id)
),
obs as (
    select w.store, w.ppg_id, w.week_id
    from {{ ref('int_ppg_price_week') }} w join {{ ref('ppg_modelling_set') }} m using (ppg_id)
),
pairs as (
    select f.ppg_id, o.ppg_id as rival_ppg_id, count(*) as n_both
    from focal f join obs o on o.store = f.store and o.week_id = f.week_id and o.ppg_id <> f.ppg_id
    group by 1, 2
),
n as (select ppg_id, count(*) as n_focal from focal group by 1),
scored as (
    select pr.ppg_id, pr.rival_ppg_id, pr.n_both / n.n_focal as cooccurrence_share, mr.revenue as rival_revenue,
           mr.pack_count = mf.pack_count as same_pack
    from pairs pr join n using (ppg_id)
    join {{ ref('ppg_modelling_set') }} mf on mf.ppg_id = pr.ppg_id
    join {{ ref('ppg_modelling_set') }} mr on mr.ppg_id = pr.rival_ppg_id
    where mr.brand_family <> mf.brand_family
)
select * from (
    select *, row_number() over (partition by ppg_id order by floor(cooccurrence_share * 20) desc, same_pack desc, rival_revenue desc) as rival_rank
    from scored where cooccurrence_share >= 0.9
) where rival_rank <= 3
