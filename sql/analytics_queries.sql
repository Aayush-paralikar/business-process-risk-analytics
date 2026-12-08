-- Named Analytical SQL Queries for Accounts Payable & Internal Controls Review
-- Each block begins with "-- name: <query_name>" so the Python database layer
-- executes the exact queries documented here without duplicating SQL strings.

-- name: transaction_audit_base
SELECT *
FROM vw_transaction_audit_base
ORDER BY invoice_date DESC, invoice_id ASC;

-- name: duplicate_exact_invoices
WITH normalized_invoices AS (
    SELECT
        i.invoice_id,
        i.vendor_id,
        v.vendor_name,
        i.invoice_number,
        LOWER(TRIM(i.invoice_number)) AS norm_invoice_number,
        i.invoice_date,
        i.amount,
        i.approval_status,
        COUNT(*) OVER (
            PARTITION BY i.vendor_id, LOWER(TRIM(i.invoice_number))
        ) AS duplicate_group_count,
        ROW_NUMBER() OVER (
            PARTITION BY i.vendor_id, LOWER(TRIM(i.invoice_number))
            ORDER BY i.invoice_date ASC, i.invoice_id ASC
        ) AS occurrence_rank
    FROM invoices i
    JOIN vendors v ON i.vendor_id = v.vendor_id
)
SELECT
    invoice_id,
    vendor_id,
    vendor_name,
    invoice_number,
    norm_invoice_number,
    invoice_date,
    amount,
    approval_status,
    duplicate_group_count,
    occurrence_rank
FROM normalized_invoices
WHERE duplicate_group_count > 1
ORDER BY vendor_id ASC, norm_invoice_number ASC, occurrence_rank ASC;

-- name: duplicate_same_amount_window
SELECT
    i1.invoice_id,
    i1.vendor_id,
    v.vendor_name,
    i1.invoice_number,
    i1.invoice_date,
    i1.amount,
    GROUP_CONCAT(i2.invoice_id, ', ') AS matching_invoice_ids,
    GROUP_CONCAT(i2.invoice_number, ', ') AS matching_invoice_numbers,
    MIN(CAST(ABS(julianday(i1.invoice_date) - julianday(i2.invoice_date)) AS INTEGER)) AS min_days_apart,
    COUNT(DISTINCT i2.invoice_id) AS matching_count
FROM invoices i1
JOIN invoices i2
    ON i1.vendor_id = i2.vendor_id
    AND i1.invoice_id <> i2.invoice_id
    AND ABS(i1.amount - i2.amount) < 0.005
    AND LOWER(TRIM(i1.invoice_number)) <> LOWER(TRIM(i2.invoice_number))
    AND ABS(julianday(i1.invoice_date) - julianday(i2.invoice_date)) <= :window_days
JOIN vendors v ON i1.vendor_id = v.vendor_id
GROUP BY
    i1.invoice_id,
    i1.vendor_id,
    v.vendor_name,
    i1.invoice_number,
    i1.invoice_date,
    i1.amount
ORDER BY i1.vendor_id ASC, i1.invoice_date ASC, i1.invoice_id ASC;

-- name: unapproved_payments
SELECT
    p.payment_id,
    p.invoice_id,
    i.invoice_number,
    i.vendor_id,
    v.vendor_name,
    i.department,
    i.invoice_date,
    p.payment_date,
    i.amount AS invoice_amount,
    p.payment_amount,
    p.payment_method,
    p.payment_status,
    i.approval_status,
    i.approver_id,
    p.released_by
FROM payments p
JOIN invoices i ON p.invoice_id = i.invoice_id
JOIN vendors v ON i.vendor_id = v.vendor_id
WHERE p.payment_status IN ('Settled', 'Processing')
  AND (
      i.approval_status <> 'Approved'
      OR i.approver_id IS NULL
      OR TRIM(i.approver_id) = ''
  )
ORDER BY p.payment_amount DESC, p.payment_date DESC;

-- name: high_value_candidates
WITH category_baseline AS (
    SELECT
        v.category,
        COUNT(*) AS category_invoice_count,
        ROUND(AVG(i.amount), 2) AS category_mean_amount,
        ROUND(MAX(i.amount), 2) AS category_max_amount
    FROM invoices i
    JOIN vendors v ON i.vendor_id = v.vendor_id
    GROUP BY v.category
)
SELECT
    b.invoice_id,
    b.invoice_number,
    b.vendor_id,
    b.vendor_name,
    b.vendor_category,
    b.department,
    b.invoice_date,
    b.amount,
    b.po_number,
    b.approval_status,
    cb.category_invoice_count,
    cb.category_mean_amount,
    CASE
        WHEN b.amount >= :hard_threshold THEN 1 ELSE 0
    END AS exceeds_hard_threshold,
    CASE
        WHEN b.amount >= :no_po_threshold AND (b.po_number IS NULL OR TRIM(b.po_number) = '') THEN 1 ELSE 0
    END AS high_value_missing_po
FROM vw_transaction_audit_base b
JOIN category_baseline cb ON b.vendor_category = cb.category
WHERE b.amount >= :hard_threshold
   OR (b.amount >= :no_po_threshold AND (b.po_number IS NULL OR TRIM(b.po_number) = ''))
ORDER BY b.amount DESC, b.invoice_date DESC;

-- name: missing_vendor_information
WITH vendor_activity AS (
    SELECT
        i.vendor_id,
        COUNT(DISTINCT i.invoice_id) AS invoice_count,
        COALESCE(SUM(i.amount), 0.0) AS total_billed
    FROM invoices i
    GROUP BY i.vendor_id
)
SELECT
    v.vendor_id,
    v.vendor_name,
    v.category,
    v.status,
    v.country,
    v.tax_id,
    v.bank_account_last4,
    v.email,
    COALESCE(va.invoice_count, 0) AS invoice_count,
    ROUND(COALESCE(va.total_billed, 0.0), 2) AS total_billed,
    CASE WHEN v.tax_id IS NULL OR TRIM(v.tax_id) = '' THEN 1 ELSE 0 END AS missing_tax_id,
    CASE WHEN v.bank_account_last4 IS NULL OR TRIM(v.bank_account_last4) = '' THEN 1 ELSE 0 END AS missing_bank_account,
    CASE WHEN v.email IS NULL OR TRIM(v.email) = '' THEN 1 ELSE 0 END AS missing_email,
    CASE WHEN v.status <> 'Active' THEN 1 ELSE 0 END AS non_active_status,
    (
        CASE WHEN v.tax_id IS NULL OR TRIM(v.tax_id) = '' THEN 1 ELSE 0 END
        + CASE WHEN v.bank_account_last4 IS NULL OR TRIM(v.bank_account_last4) = '' THEN 1 ELSE 0 END
        + CASE WHEN v.email IS NULL OR TRIM(v.email) = '' THEN 1 ELSE 0 END
    ) AS missing_field_count
FROM vendors v
LEFT JOIN vendor_activity va ON v.vendor_id = va.vendor_id
WHERE v.tax_id IS NULL OR TRIM(v.tax_id) = ''
   OR v.bank_account_last4 IS NULL OR TRIM(v.bank_account_last4) = ''
   OR v.email IS NULL OR TRIM(v.email) = ''
   OR v.status <> 'Active'
ORDER BY missing_field_count DESC, total_billed DESC, v.vendor_id ASC;

-- name: inactive_vendor_transactions
SELECT
    b.invoice_id,
    b.invoice_number,
    b.vendor_id,
    b.vendor_name,
    b.vendor_status,
    b.invoice_date,
    b.amount,
    b.total_paid_amount,
    b.payment_statuses
FROM vw_transaction_audit_base b
WHERE b.vendor_status <> 'Active'
ORDER BY b.amount DESC, b.invoice_date DESC;

-- name: overpayments_and_split_excess
SELECT
    b.invoice_id,
    b.invoice_number,
    b.vendor_id,
    b.vendor_name,
    b.invoice_date,
    b.amount AS invoice_amount,
    b.active_payment_count,
    b.total_paid_amount,
    ROUND(b.total_paid_amount - b.amount, 2) AS excess_amount,
    b.payment_ids
FROM vw_transaction_audit_base b
WHERE b.total_paid_amount > (b.amount + :tolerance)
ORDER BY excess_amount DESC, b.invoice_date DESC;

-- name: segregation_of_duties_gaps
SELECT DISTINCT
    i.invoice_id,
    i.invoice_number,
    i.vendor_id,
    v.vendor_name,
    i.invoice_date,
    i.amount,
    i.submitted_by,
    i.approver_id,
    p.released_by,
    CASE
        WHEN i.approver_id IS NOT NULL AND LOWER(TRIM(i.submitted_by)) = LOWER(TRIM(i.approver_id)) THEN 1 ELSE 0
    END AS self_approved,
    CASE
        WHEN p.payment_id IS NOT NULL
         AND p.payment_status IN ('Settled', 'Processing')
         AND LOWER(TRIM(i.submitted_by)) = LOWER(TRIM(p.released_by)) THEN 1 ELSE 0
    END AS self_released
FROM invoices i
JOIN vendors v ON i.vendor_id = v.vendor_id
LEFT JOIN payments p ON i.invoice_id = p.invoice_id
WHERE (
    i.approver_id IS NOT NULL
    AND LOWER(TRIM(i.submitted_by)) = LOWER(TRIM(i.approver_id))
)
OR (
    p.payment_id IS NOT NULL
    AND p.payment_status IN ('Settled', 'Processing')
    AND LOWER(TRIM(i.submitted_by)) = LOWER(TRIM(p.released_by))
)
ORDER BY i.amount DESC, i.invoice_date DESC;

-- name: monthly_spend_summary
WITH monthly_base AS (
    SELECT
        SUBSTR(b.invoice_date, 1, 7) AS invoice_month,
        COUNT(*) AS invoice_count,
        ROUND(SUM(b.amount), 2) AS total_billed,
        ROUND(SUM(b.total_paid_amount), 2) AS total_paid,
        SUM(
            CASE
                WHEN b.active_payment_count > 0
                 AND (b.approval_status <> 'Approved' OR b.approver_id IS NULL OR TRIM(b.approver_id) = '')
                THEN 1 ELSE 0
            END
        ) AS unapproved_paid_count
    FROM vw_transaction_audit_base b
    GROUP BY SUBSTR(b.invoice_date, 1, 7)
)
SELECT
    invoice_month,
    invoice_count,
    total_billed,
    total_paid,
    unapproved_paid_count,
    ROUND(total_billed - LAG(total_billed) OVER (ORDER BY invoice_month), 2) AS mom_billed_change
FROM monthly_base
ORDER BY invoice_month ASC;

-- name: vendor_master_summary
SELECT
    v.vendor_id,
    v.vendor_name,
    v.category,
    v.status,
    v.country,
    v.tax_id,
    v.bank_account_last4,
    v.email,
    COUNT(b.invoice_id) AS invoice_count,
    ROUND(COALESCE(SUM(b.amount), 0.0), 2) AS total_billed,
    ROUND(COALESCE(SUM(b.total_paid_amount), 0.0), 2) AS total_paid,
    SUM(
        CASE
            WHEN b.active_payment_count > 0
             AND (b.approval_status <> 'Approved' OR b.approver_id IS NULL OR TRIM(b.approver_id) = '')
            THEN 1 ELSE 0
        END
    ) AS unapproved_payment_count,
    (
        CASE WHEN v.tax_id IS NULL OR TRIM(v.tax_id) = '' THEN 1 ELSE 0 END
        + CASE WHEN v.bank_account_last4 IS NULL OR TRIM(v.bank_account_last4) = '' THEN 1 ELSE 0 END
        + CASE WHEN v.email IS NULL OR TRIM(v.email) = '' THEN 1 ELSE 0 END
    ) AS missing_field_count
FROM vendors v
LEFT JOIN vw_transaction_audit_base b ON v.vendor_id = b.vendor_id
GROUP BY
    v.vendor_id,
    v.vendor_name,
    v.category,
    v.status,
    v.country,
    v.tax_id,
    v.bank_account_last4,
    v.email
ORDER BY total_billed DESC, v.vendor_id ASC;
