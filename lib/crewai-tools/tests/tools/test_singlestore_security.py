import unittest
from unittest.mock import MagicMock, patch
import sys

# Mock external dependencies for isolated testing
sys.modules['singlestoredb'] = MagicMock()
sys.modules['sqlalchemy'] = MagicMock()
sys.modules['sqlalchemy.pool'] = MagicMock()
sys.modules['pydantic'] = MagicMock()
sys.modules['crewai'] = MagicMock()
sys.modules['crewai.tools'] = MagicMock()
sys.modules['click'] = MagicMock()
sys.modules['requests'] = MagicMock()
sys.modules['embedchain'] = MagicMock()
sys.modules['embedchain.models'] = MagicMock()

# Mock BaseTool and EnvVar which are used in the class definition
class MockBaseTool:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
    def _generate_description(self):
        pass

sys.modules['crewai.tools'].BaseTool = MockBaseTool
sys.modules['crewai.tools'].EnvVar = MagicMock()

# Mock pydantic.BaseModel and Field
sys.modules['pydantic'].BaseModel = MockBaseTool
sys.modules['pydantic'].Field = MagicMock()

# Import the tool using a method that doesn't rely on the full environment
import importlib.util
import os

def load_tool():
    file_path = "lib/crewai-tools/src/crewai_tools/tools/singlestore_search_tool/singlestore_search_tool.py"
    if not os.path.exists(file_path):
        # Handle case where test is run from different directory
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(current_dir, "../../../src/crewai_tools/tools/singlestore_search_tool/singlestore_search_tool.py")

    spec = importlib.util.spec_from_file_location("singlestore_search_tool", file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["singlestore_search_tool"] = module
    spec.loader.exec_module(module)
    return module.SingleStoreSearchTool

SingleStoreSearchTool = load_tool()

class TestSingleStoreSecurity(unittest.TestCase):
    @patch('singlestore_search_tool.connect')
    @patch('singlestore_search_tool.QueuePool')
    def test_initialize_tables_parameterized_query(self, mock_pool, mock_connect):
        # Setup mocks
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_connect.return_value = mock_conn
        mock_pool.return_value.connect.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        # Mock SHOW TABLES to return a malicious table name
        malicious_table_name = "users; DROP TABLE users; --"
        mock_cursor.fetchall.side_effect = [
            [(malicious_table_name,)], # For SHOW TABLES
            [('id', 'int'), ('name', 'varchar')] # For SELECT from INFORMATION_SCHEMA
        ]

        # Initialize the tool
        tool = SingleStoreSearchTool(
            tables=[malicious_table_name],
            host="localhost",
            user="root",
            password="password",
            database="test_db"
        )

        # Verify that the f-string version is NOT called
        for call in mock_cursor.execute.call_args_list:
            query = call[0][0]
            self.assertNotIn(f"SHOW COLUMNS FROM {malicious_table_name}", query)

        # Verify that the parameterized version IS called
        found_parameterized = False
        for call in mock_cursor.execute.call_args_list:
            query = call[0][0]
            args = call[0][1] if len(call[0]) > 1 else None
            if "INFORMATION_SCHEMA.COLUMNS" in query and (malicious_table_name,) == args:
                found_parameterized = True
                break

        self.assertTrue(found_parameterized, "Parameterized query for INFORMATION_SCHEMA.COLUMNS not found")

    @patch('singlestore_search_tool.connect')
    @patch('singlestore_search_tool.QueuePool')
    def test_initialize_tables_qualified_name(self, mock_pool, mock_connect):
        # Setup mocks
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_connect.return_value = mock_conn
        mock_pool.return_value.connect.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        qualified_table = "mydb.mytable"
        mock_cursor.fetchall.side_effect = [
            [(qualified_table,)], # For SHOW TABLES
            [('id', 'int')] # For SELECT from INFORMATION_SCHEMA
        ]

        # Initialize the tool
        tool = SingleStoreSearchTool(
            tables=[qualified_table],
            host="localhost",
            database="test_db"
        )

        # Verify that the parameterized version IS called with correct split
        found_correct_query = False
        for call in mock_cursor.execute.call_args_list:
            query = call[0][0]
            args = call[0][1] if len(call[0]) > 1 else None
            if "INFORMATION_SCHEMA.COLUMNS" in query and args == ("mytable", "mydb"):
                found_correct_query = True
                break

        self.assertTrue(found_correct_query, "Correct parameterized query for qualified table not found")

    def test_validate_query_prevents_multi_statement(self):
        tool = MagicMock(spec=SingleStoreSearchTool)
        tool._validate_query = SingleStoreSearchTool._validate_query.__get__(tool, SingleStoreSearchTool)

        # Valid queries
        self.assertTrue(tool._validate_query("SELECT * FROM users")[0])
        self.assertTrue(tool._validate_query("SELECT * FROM users;")[0])
        self.assertTrue(tool._validate_query("SELECT * FROM users;  ")[0])

        # Invalid multi-statement queries
        valid, message = tool._validate_query("SELECT * FROM users; DROP TABLE users")
        self.assertFalse(valid)
        self.assertIn("Multiple SQL statements are not allowed", message)

        valid, _ = tool._validate_query("SELECT * FROM users; SELECT 1")
        self.assertFalse(valid)

    @patch('singlestore_search_tool.connect')
    @patch('singlestore_search_tool.QueuePool')
    def test_run_prevents_injected_query(self, mock_pool, mock_connect):
        # Setup mocks
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_connect.return_value = mock_conn
        mock_pool.return_value.connect.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        # Initialize tool (bypassing init logic)
        with patch.object(SingleStoreSearchTool, '_initialize_tables', return_value=None):
            tool = SingleStoreSearchTool(host="localhost")

        # Attempt to run a malicious query
        result = tool._run("SELECT * FROM users; DROP TABLE users")

        self.assertIn("Invalid search query", result)
        self.assertIn("Multiple SQL statements are not allowed", result)

        # Verify that no query was executed on the cursor
        mock_cursor.execute.assert_not_called()

if __name__ == "__main__":
    unittest.main()
