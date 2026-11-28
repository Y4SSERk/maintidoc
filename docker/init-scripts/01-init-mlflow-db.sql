-- Create dedicated database for MLflow tracking metadata
-- This script runs automatically on the first PostgreSQL container initialization.
CREATE DATABASE mlflow_db;
GRANT ALL PRIVILEGES ON DATABASE mlflow_db TO maintidoc;
