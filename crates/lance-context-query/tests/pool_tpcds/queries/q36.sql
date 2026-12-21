-- TPC-DS query 36 without its ROLLUP (SQLite has none): each class's gross
-- margin in four states, ranked within its category.
SELECT sum(ss_net_profit) / sum(ss_ext_sales_price) AS gross_margin,
       i_category, i_class,
       rank() OVER (PARTITION BY i_category
                    ORDER BY sum(ss_net_profit) / sum(ss_ext_sales_price) ASC NULLS LAST)
         AS rank_within_parent
FROM store_sales, date_dim d1, item, store
WHERE d1.d_year = 2001
  AND d1.d_date_sk = ss_sold_date_sk
  AND i_item_sk = ss_item_sk
  AND s_store_sk = ss_store_sk
  AND s_state IN ('TN', 'GA', 'SD', 'AL')
GROUP BY i_category, i_class
ORDER BY i_category NULLS LAST, rank_within_parent, i_class NULLS LAST,
         gross_margin NULLS LAST
LIMIT 100
