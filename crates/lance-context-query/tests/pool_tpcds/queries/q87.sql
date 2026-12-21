-- TPC-DS query 87 over two channels: customers (by name and day) who bought
-- in the stores in a year but not from the catalog that day (EXCEPT).
SELECT count(*) AS cnt FROM (
  SELECT DISTINCT c_last_name, c_first_name, d_date_sk
  FROM store_sales, date_dim, customer
  WHERE store_sales.ss_sold_date_sk = date_dim.d_date_sk
    AND store_sales.ss_customer_sk = customer.c_customer_sk
    AND d_month_seq BETWEEN 1188 AND 1188 + 11
  EXCEPT
  SELECT DISTINCT c_last_name, c_first_name, d_date_sk
  FROM catalog_sales, date_dim, customer
  WHERE catalog_sales.cs_sold_date_sk = date_dim.d_date_sk
    AND catalog_sales.cs_bill_customer_sk = customer.c_customer_sk
    AND d_month_seq BETWEEN 1188 AND 1188 + 11
) cool_cust
