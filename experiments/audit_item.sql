SELECT p.split, p.day, p.item_id,
       COUNT(h.target) AS n,
       (COALESCE(SUM(h.target), 0) + 0.6) / (COUNT(h.target) + 30.0) AS past_gain
FROM probes AS p
LEFT JOIN history AS h
  ON h.item_id = p.item_id
 AND h.day <= MIN(p.day, :test_start) - 2
GROUP BY p.split, p.day, p.item_id
