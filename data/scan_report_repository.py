import asyncio
import asyncpg
import json
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any
from pathlib import Path

import numpy as np


class CustomJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder to handle numpy types and other non-serializable objects"""

    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif hasattr(obj, 'isoformat'):  # datetime objects
            return obj.isoformat()
        return super().default(obj)


def safe_json_dumps(obj: Any) -> str:
    """Safely serialize object to JSON string"""
    return json.dumps(obj, cls=CustomJSONEncoder, ensure_ascii=False)
class ScanReportRepositoryError(Exception):
    """Base exception for scan report repository errors"""
    pass

class ScanReportRepository:
    """Repository for managing scan reports in PostgreSQL database"""

    def __init__(self, database_url: str = None, logger: logging.Logger = None):
        self.database_url = database_url or "postgresql://postgres:admin@localhost:5432/market_data"
        self.logger = logger or logging.getLogger(__name__)
        self._pool = None
        self._initialized = False

    async def initialize(self):
        """Initialize database connection pool and create tables"""
        if self._initialized:
            return

        try:
            self._pool = await asyncpg.create_pool(
                self.database_url,
                min_size=3,
                max_size=10,
                command_timeout=60
            )
            await self._setup_database()
            self._initialized = True
            self.logger.info("ScanReportRepository initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize ScanReportRepository: {e}")
            raise ScanReportRepositoryError(f"Database initialization failed: {e}")

    async def close(self):
        """Close database connection pool"""
        if self._pool:
            await self._pool.close()
            self._pool = None
            self._initialized = False
            self.logger.info("ScanReportRepository closed")

    async def _setup_database(self):
        """Set up database tables and indexes"""
        async with self._pool.acquire() as conn:
            # Create scan_reports table
            await conn.execute('''
                CREATE TABLE IF NOT EXISTS scan_reports (
                    id SERIAL PRIMARY KEY,
                    ticker VARCHAR(10) NOT NULL,
                    scan_timestamp TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
                    report_bag JSONB NOT NULL, 
                    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
                )
            ''')

            # Create indexes for better query performance
            indexes = [
                'CREATE INDEX IF NOT EXISTS idx_scan_reports_ticker ON scan_reports(ticker)',
                'CREATE INDEX IF NOT EXISTS idx_scan_reports_scan_timestamp ON scan_reports(scan_timestamp)',
                'CREATE INDEX IF NOT EXISTS idx_scan_reports_created_at ON scan_reports(created_at)',
                # GIN index for JSONB queries
                'CREATE INDEX IF NOT EXISTS idx_scan_reports_report_bag ON scan_reports USING GIN(report_bag)'
            ]

            for index_sql in indexes:
                try:
                    await conn.execute(index_sql)
                except Exception as e:
                    self.logger.warning(f"Index creation warning: {e}")

            # Create trigger function to update updated_at timestamp
            await conn.execute('''
                CREATE OR REPLACE FUNCTION update_updated_at_column()
                RETURNS TRIGGER AS $$
                BEGIN
                    NEW.updated_at = NOW();
                    RETURN NEW;
                END;
                $$ language 'plpgsql'
            ''')

            # Create trigger
            await conn.execute('''
                DO $$
                BEGIN
                    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgname = 'update_scan_reports_updated_at') THEN
                        CREATE TRIGGER update_scan_reports_updated_at
                            BEFORE UPDATE ON scan_reports
                            FOR EACH ROW
                            EXECUTE FUNCTION update_updated_at_column();
                    END IF;
                END $$
            ''')

    async def add_scan_report(self, ticker: str, report_bag: Dict[str, Any]) -> int:
        """Add a new scan report to the database"""
        if not self._initialized:
            raise ScanReportRepositoryError("Repository not initialized")

        try:
            # Extract key fields from report_bag for indexing
            scan_timestamp = self._extract_scan_timestamp(report_bag)

            async with self._pool.acquire() as conn:
                result = await conn.fetchrow('''
                    INSERT INTO scan_reports 
                    (ticker, scan_timestamp, report_bag )
                    VALUES ($1, $2, $3 )
                    RETURNING id
                ''', ticker, scan_timestamp, safe_json_dumps(report_bag))

                scan_id = result['id']
                self.logger.debug(f"Added scan report for {ticker} with ID: {scan_id}")
                return scan_id

        except Exception as e:
            self.logger.error(f"Failed to add scan report for {ticker}: {e}")
            raise ScanReportRepositoryError(f"Failed to add scan report: {e}")

    async def get_scan_report_by_id(self, scan_id: int) -> Optional[Dict[str, Any]]:
        """Get a scan report by ID"""
        if not self._initialized:
            raise ScanReportRepositoryError("Repository not initialized")

        try:
            async with self._pool.acquire() as conn:
                result = await conn.fetchrow('''
                    SELECT id, ticker, scan_timestamp, report_bag, created_at, updated_at
                    FROM scan_reports 
                    WHERE id = $1
                ''', scan_id)

                if result:
                    return {
                        'id': result['id'],
                        'ticker': result['ticker'],
                        'scan_timestamp': result['scan_timestamp'],
                        'report_bag': json.loads(result['report_bag']),
                        'created_at': result['created_at'],
                        'updated_at': result['updated_at']
                    }
                return None

        except Exception as e:
            self.logger.error(f"Failed to get scan report {scan_id}: {e}")
            raise ScanReportRepositoryError(f"Failed to get scan report: {e}")

    async def get_scan_reports_by_ticker(self, ticker: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Get scan reports for a specific ticker"""
        if not self._initialized:
            raise ScanReportRepositoryError("Repository not initialized")

        try:
            async with self._pool.acquire() as conn:
                results = await conn.fetch('''
                    SELECT id, ticker, scan_timestamp, report_bag, created_at, updated_at
                    FROM scan_reports 
                    WHERE ticker = $1
                    ORDER BY scan_timestamp DESC
                    LIMIT $2
                ''', ticker, limit)

                return [
                    {
                        'id': row['id'],
                        'ticker': row['ticker'],
                        'scan_timestamp': row['scan_timestamp'],
                        'report_bag': json.loads(row['report_bag']),
                        'created_at': row['created_at'],
                        'updated_at': row['updated_at']
                    }
                    for row in results
                ]

        except Exception as e:
            self.logger.error(f"Failed to get scan reports for {ticker}: {e}")
            raise ScanReportRepositoryError(f"Failed to get scan reports: {e}")


    async def delete_old_scan_reports(self, days_to_keep: int = 30) -> int:
        """Delete scan reports older than specified days"""
        if not self._initialized:
            raise ScanReportRepositoryError("Repository not initialized")

        try:
            async with self._pool.acquire() as conn:
                result = await conn.fetchrow('''
                    DELETE FROM scan_reports 
                    WHERE created_at < NOW() - INTERVAL '%s days'
                    RETURNING COUNT(*)
                ''', days_to_keep)

                deleted_count = result['count'] if result else 0
                self.logger.info(f"Deleted {deleted_count} old scan reports")
                return deleted_count

        except Exception as e:
            self.logger.error(f"Failed to delete old scan reports: {e}")
            raise ScanReportRepositoryError(f"Failed to delete old scan reports: {e}")



    def _extract_scan_timestamp(self, report_bag: Dict[str, Any]) -> datetime:
        """Extract scan timestamp from report bag"""
        # Try different timestamp fields
        timestamp_str = (
            report_bag.get('scan_start') or
            report_bag.get('timestamp') or
            report_bag.get('analysis_timestamp')
        )

        if timestamp_str:
            try:
                return datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
            except (ValueError, AttributeError):
                pass

        # Fallback to current time
        return datetime.now()

    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on the repository"""
        if not self._initialized:
            return {"status": "error", "message": "Repository not initialized"}

        try:
            async with self._pool.acquire() as conn:
                # Test basic connectivity
                result = await conn.fetchrow('SELECT 1 as test')
                if result['test'] != 1:
                    return {"status": "error", "message": "Database connectivity test failed"}

                # Get table info
                table_info = await conn.fetchrow('''
                    SELECT COUNT(*) as total_reports,
                           MAX(created_at) as last_report
                    FROM scan_reports
                ''')

                return {
                    "status": "healthy",
                    "total_reports": table_info['total_reports'],
                    "last_report": table_info['last_report'],
                    "pool_size": self._pool.get_size(),
                    "pool_free": self._pool.get_size() - self._pool.get_idle_size()
                }

        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            return {"status": "error", "message": str(e)}

# async def example_scan_report_usage():
#     """Example demonstrating ScanReportRepository usage"""
#     repo = ScanReportRepository()
#
#     try:
#         # Initialize the repository
#         await repo.initialize()
#         print("ScanReportRepository initialized successfully")
#
#         # Sample report bag data (as would come from check_entry_conditions)
#         sample_report_bag = {
#             "scan_id": "scan_AAPL_1234567890",
#             "ticker": "AAPL",
#             "scan_start": "2024-01-15T14:30:00",
#             "scan_end": "2024-01-15T14:30:02",
#             "scan_duration_ms": 2000,
#             "analysis_timestamp": "2024-01-15T14:30:00",
#             "candle_count": 100,
#             "scanner_version": "2.1.0",
#             "status": "approved",
#             "all_conditions_met": True,
#             "failed_count": 0,
#             "conditions_failed": [],
#             "current_candle": {
#                 "timestamp": "2024-01-15T14:30:00",
#                 "open": 150.25,
#                 "high": 151.50,
#                 "low": 150.10,
#                 "close": 151.25,
#                 "volume": 125000,
#                 "vwap": 150.85,
#                 "vwap_slope": 0.0025,
#                 "ema8": 150.90,
#                 "ema20": 150.45,
#                 "ema39": 149.95,
#                 "atr": 2.15,
#                 "supertrend": 1,
#                 "tsl": 148.50,
#                 "body_size": 1.00,
#                 "range_size": 1.40,
#                 "is_bull_bar": True,
#                 "is_strong_bull_bar": True,
#                 "is_green": True
#             },
#             "zsignal": {
#                 "present": True,
#                 "signal_type": "BOTTOM",
#                 "uptrend": True,
#                 "price": 150.25,
#                 "support": 149.85,
#                 "resistance": 152.00
#             },
#             "signals": {
#                 "signal_found": True,
#                 "z_signal_found": True,
#                 "liberal_range": 152.50
#             },
#             "adx_value": 28.5,
#             "plus_di": 25.8,
#             "minus_di": 18.2,
#             "adx_signal": True,
#             "supertrend_bullish": True,
#             "trade_execution": {
#                 "entry_price": 151.25,
#                 "stop_loss": 148.50,
#                 "take_profit": 155.00,
#                 "quantity": 100,
#                 "execution_timestamp": "2024-01-15T14:30:01"
#             },
#             "order_result": {
#                 "success": True,
#                 "order_id": "order_789123",
#                 "order_timestamp": "2024-01-15T14:30:01"
#             }
#         }
#
#         # 1. Add a scan report
#         scan_id = await repo.add_scan_report("AAPL", sample_report_bag)
#         print(f"Added scan report with ID: {scan_id}")
#
#         # 2. Add a failed scan report
#         failed_report_bag = {
#             "scan_id": "scan_TSLA_1234567891",
#             "ticker": "TSLA",
#             "scan_start": "2024-01-15T14:31:00",
#             "scan_end": "2024-01-15T14:31:01",
#             "status": "rejected",
#             "all_conditions_met": False,
#             "conditions_failed": ["supertrend_not_bullish", "adx_not_bullish"],
#             "failed_count": 2,
#             "exit_reason": "failed_conditions",
#             "current_candle": {
#                 "timestamp": "2024-01-15T14:31:00",
#                 "close": 220.50,
#                 "volume": 85000,
#                 "is_strong_bull_bar": False
#             },
#             "signals": {
#                 "signal_found": False,
#                 "z_signal_found": False
#             }
#         }
#
#         failed_scan_id = await repo.add_scan_report("TSLA", failed_report_bag)
#         print(f"Added failed scan report with ID: {failed_scan_id}")
#
#         # 3. Get scan report by ID
#         retrieved_report = await repo.get_scan_report_by_id(scan_id)
#         if retrieved_report:
#             print(f"Retrieved report for {retrieved_report['ticker']}")
#             print(f"Entry price: {retrieved_report['report_bag']['current_candle']['close']}")
#
#         # 4. Get scan reports by ticker
#         aapl_reports = await repo.get_scan_reports_by_ticker("AAPL", limit=10)
#         print(f"Found {len(aapl_reports)} reports for AAPL")
#
#
#
#
#         # 8. Demonstrate JSONB querying capabilities
#         # Note: These would be custom methods you might add for specific queries
#         print("\n--- Advanced Usage Examples ---")
#
#         # Query for reports with specific conditions
#         async with repo._pool.acquire() as conn:
#             # Find reports where ADX was above 25
#             high_adx_reports = await conn.fetch('''
#                 SELECT ticker, scan_timestamp, report_bag->>'adx_value' as adx
#                 FROM scan_reports
#                 WHERE (report_bag->>'adx_value')::float > 25
#                 ORDER BY scan_timestamp DESC
#                 LIMIT 5
#             ''')
#
#             print(f"Reports with ADX > 25:")
#             for report in high_adx_reports:
#                 print(f"  {report['ticker']}: ADX {report['adx']}")
#
#
#
#         # 9. Health check
#         health = await repo.health_check()
#         print(f"\nRepository health: {health}")
#
#         # 10. Performance example - batch operations
#         print("\n--- Batch Operations Example ---")
#         batch_reports = []
#         tickers = ["MSFT", "GOOGL", "META"]
#
#         for i, ticker in enumerate(tickers):
#             batch_report = {
#                 "scan_id": f"batch_{ticker}_{i}",
#                 "ticker": ticker,
#                 "scan_start": "2024-01-15T15:00:00",
#                 "status": "rejected" if i % 2 == 0 else "approved",
#                 "current_candle": {"close": 100 + i * 10}
#             }
#             batch_reports.append((ticker, batch_report))
#
#         # Add batch reports
#         for ticker, report in batch_reports:
#             await repo.add_scan_report(ticker, report)
#
#         print(f"Added {len(batch_reports)} batch reports")
#
#
#
#     except Exception as e:
#         print(f"Error during example execution: {e}")
#
#     finally:
#         # Always close the repository
#         await repo.close()
#         print("Repository closed successfully")
#
#
# # Additional helper function for real-world integration
# async def save_scan_report_from_scanner(scanner_service, ticker: str, report_bag: dict):
#     """Helper function to save scan reports in the scanner service"""
#     try:
#         if hasattr(scanner_service, 'scan_report_repository'):
#             scan_id = await scanner_service.scan_report_repository.add_scan_report(ticker, report_bag)
#             scanner_service.logger.info(f"Saved scan report for {ticker} with ID: {scan_id}")
#             return scan_id
#         else:
#             scanner_service.logger.warning("Scan report repository not available")
#             return None
#     except Exception as e:
#         scanner_service.logger.error(f"Failed to save scan report for {ticker}: {e}")
#         return None





# if __name__ == "__main__":
#     # Run the example
#     asyncio.run(example_scan_report_usage())