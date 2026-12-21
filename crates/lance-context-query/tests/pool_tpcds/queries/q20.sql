-- TPC-DS query 20: query 98 over catalog sales.
SELECT i_item_id, i_item_desc, i_category, i_class, i_current_price,
       sum(cs_ext_sales_price) AS itemrevenue,
       sum(cs_ext_sales_price) * 100
         / sum(sum(cs_ext_sales_price)) OVER (PARTITION BY i_class) AS revenueratio
FROM catalog_sales, item, date_dim
WHERE cs_item_sk = i_item_sk
  AND i_category IN ('Sports', 'Books', 'Home')
  AND cs_sold_date_sk = d_date_sk
  AND d_year = 1999
  AND d_moy BETWEEN 2 AND 5
GROUP BY i_item_id, i_item_desc, i_category, i_class, i_current_price
ORDER BY i_category NULLS LAST, i_class NULLS LAST, i_item_id, i_item_desc NULLS LAST,
         revenueratio NULLS LAST, i_current_price NULLS LAST, itemrevenue NULLS LAST
LIMIT 100
