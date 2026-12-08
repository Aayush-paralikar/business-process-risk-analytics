-- Relational Schema for Business Process Risk and Internal Controls Analytics
-- Target Engine: SQLite 3

PRAGMA foreign_keys = ON;

DROP VIEW IF EXISTS vw_transaction_audit_base;
DROP TABLE IF EXISTS payments;
DROP TABLE IF EXISTS invoices;
DROP TABLE IF EXISTS vendors;

CREATE TABLE vendors (
    vendor_id TEXT PRIMARY KEY,
    vendor_name TEXT NOT NULL,
    tax_id TEXT,
    bank_account_last4 TEXT,
    email TEXT,
    category TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('Active', 'Inactive', 'Pending Review')),
    country TEXT NOT NULL,
    created_date TEXT NOT NULL
);

CREATE TABLE invoices (
    invoice_id TEXT PRIMARY KEY,
    invoice_number TEXT NOT NULL,
    vendor_id TEXT NOT NULL,
    department TEXT NOT NULL,
    invoice_date TEXT NOT NULL,
    due_date TEXT NOT NULL,
    amount REAL NOT NULL CHECK (amount >= 0),
    currency TEXT NOT NULL DEFAULT 'USD',
    po_number TEXT,
    approval_status TEXT NOT NULL CHECK (approval_status IN ('Approved', 'Pending', 'Rejected', 'Bypassed')),
    approver_id TEXT,
    description TEXT,
    submitted_by TEXT NOT NULL,
    FOREIGN KEY (vendor_id) REFERENCES vendors (vendor_id)
);

CREATE TABLE payments (
    payment_id TEXT PRIMARY KEY,
    invoice_id TEXT NOT NULL,
    payment_date TEXT NOT NULL,
    payment_amount REAL NOT NULL CHECK (payment_amount > 0),
    payment_method TEXT NOT NULL CHECK (payment_method IN ('ACH', 'Wire', 'Check', 'Corporate Card')),
    payment_status TEXT NOT NULL CHECK (payment_status IN ('Settled', 'Processing', 'Reversed')),
    released_by TEXT NOT NULL,
    FOREIGN KEY (invoice_id) REFERENCES invoices (invoice_id)
);

CREATE INDEX idx_invoices_vendor_id ON invoices (vendor_id);
CREATE INDEX idx_invoices_vendor_invnum ON invoices (vendor_id, invoice_number);
CREATE INDEX idx_invoices_date ON invoices (invoice_date);
CREATE INDEX idx_payments_invoice_id ON payments (invoice_id);

CREATE VIEW vw_transaction_audit_base AS
WITH payment_summary AS (
    SELECT
        invoice_id,
        COUNT(*) AS payment_count,
        SUM(CASE WHEN payment_status IN ('Settled', 'Processing') THEN 1 ELSE 0 END) AS active_payment_count,
        COALESCE(
            SUM(CASE WHEN payment_status IN ('Settled', 'Processing') THEN payment_amount ELSE 0.0 END),
            0.0
        ) AS total_paid_amount,
        MAX(payment_date) AS latest_payment_date,
        GROUP_CONCAT(payment_id, '; ') AS payment_ids,
        GROUP_CONCAT(DISTINCT payment_method) AS payment_methods,
        GROUP_CONCAT(DISTINCT payment_status) AS payment_statuses,
        GROUP_CONCAT(DISTINCT released_by) AS released_by_list
    FROM payments
    GROUP BY invoice_id
)
SELECT
    i.invoice_id,
    i.invoice_number,
    i.vendor_id,
    v.vendor_name,
    v.category AS vendor_category,
    v.status AS vendor_status,
    v.country AS vendor_country,
    v.tax_id AS vendor_tax_id,
    v.bank_account_last4 AS vendor_bank_last4,
    v.email AS vendor_email,
    i.department,
    i.invoice_date,
    i.due_date,
    i.amount,
    i.currency,
    i.po_number,
    i.approval_status,
    i.approver_id,
    i.description,
    i.submitted_by,
    COALESCE(ps.payment_count, 0) AS payment_count,
    COALESCE(ps.active_payment_count, 0) AS active_payment_count,
    COALESCE(ps.total_paid_amount, 0.0) AS total_paid_amount,
    ps.latest_payment_date,
    ps.payment_ids,
    ps.payment_methods,
    ps.payment_statuses,
    ps.released_by_list
FROM invoices i
JOIN vendors v ON i.vendor_id = v.vendor_id
LEFT JOIN payment_summary ps ON i.invoice_id = ps.invoice_id;
