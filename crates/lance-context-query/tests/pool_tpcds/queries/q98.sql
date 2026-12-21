-- TPC-DS query 98: each item's revenue in three categories over two
-- months, and its share of its class's revenue (a window over aggregates).
SELECT i_item_id, i_item_desc, i_category, i_class, i_current_price,
       sum(ss_ext_sales_price) AS itemrevenue,
       sum(ss_ext_sales_price) * 100
         / sum(sum(ss_ext_sales_price)) OVER (PARTITION BY i_class) AS revenueratio
FROM store_sales, item, date_dim
WHERE ss_item_sk = i_item_sk
  AND i_category IN ('Sports', 'Books', 'Home')
  AND ss_sold_date_sk = d_date_sk
  AND d_year = 1999
  AND d_moy BETWEEN 2 AND 3
GROUP BY i_item_id, i_item_desc, i_category, i_class, i_current_price
ORDER BY i_category NULLS LAST, i_class NULLS LAST, i_item_id, i_item_desc NULLS LAST,
         revenueratio NULLS LAST, i_current_price NULLS LAST, itemrevenue NULLS LAST
LIMIT 100
