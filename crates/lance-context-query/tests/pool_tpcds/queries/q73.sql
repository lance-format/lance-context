-- TPC-DS query 73: customers with one to five lines on a ticket bought on
-- the first five days of a month by well-off households with more
-- dependents than vehicles (integer division in a CASE).
SELECT c_last_name, c_first_name, c_salutation, c_preferred_cust_flag,
       ss_ticket_number, cnt
FROM (SELECT ss_ticket_number, ss_customer_sk, count(*) AS cnt
      FROM store_sales, date_dim, store, household_demographics
      WHERE ss_sold_date_sk = d_date_sk
        AND ss_store_sk = s_store_sk
        AND ss_hdemo_sk = hd_demo_sk
        AND d_dom BETWEEN 1 AND 5
        AND (hd_buy_potential = '>10000' OR hd_buy_potential = 'Unknown')
        AND hd_vehicle_count > 0
        AND CASE WHEN hd_vehicle_count > 0 THEN hd_dep_count / hd_vehicle_count
                 ELSE NULL END > 1
        AND d_year IN (1999, 2000, 2001)
        AND s_county IN ('Williamson County', 'Franklin Parish', 'Bronx County',
                         'Orange County')
      GROUP BY ss_ticket_number, ss_customer_sk) dj,
     customer
WHERE ss_customer_sk = c_customer_sk
  AND cnt BETWEEN 1 AND 5
ORDER BY cnt DESC, c_last_name NULLS LAST, c_first_name NULLS LAST,
         c_salutation NULLS LAST, c_preferred_cust_flag NULLS LAST, ss_ticket_number
