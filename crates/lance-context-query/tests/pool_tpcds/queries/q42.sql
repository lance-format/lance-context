-- TPC-DS query 42: one manager's revenue by category in a month.
SELECT dt.d_year AS d_year, item.i_category_id AS i_category_id,
       item.i_category AS i_category, sum(ss_ext_sales_price) AS total
FROM date_dim dt, store_sales, item
WHERE dt.d_date_sk = store_sales.ss_sold_date_sk
  AND store_sales.ss_item_sk = item.i_item_sk
  AND item.i_manager_id = 1
  AND dt.d_moy = 11
  AND dt.d_year = 2000
GROUP BY dt.d_year, item.i_category_id, item.i_category
ORDER BY total DESC NULLS LAST, d_year, i_category_id, i_category NULLS LAST
LIMIT 100
