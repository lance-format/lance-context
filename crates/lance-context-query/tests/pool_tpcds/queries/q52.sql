-- TPC-DS query 52: one manager's revenue by brand in a month.
SELECT dt.d_year AS d_year, item.i_brand_id AS brand_id, item.i_brand AS brand,
       sum(ss_ext_sales_price) AS ext_price
FROM date_dim dt, store_sales, item
WHERE dt.d_date_sk = store_sales.ss_sold_date_sk
  AND store_sales.ss_item_sk = item.i_item_sk
  AND item.i_manager_id = 1
  AND dt.d_moy = 12
  AND dt.d_year = 1998
GROUP BY dt.d_year, item.i_brand, item.i_brand_id
ORDER BY d_year, ext_price DESC NULLS LAST, brand_id NULLS LAST, brand NULLS LAST
LIMIT 100
