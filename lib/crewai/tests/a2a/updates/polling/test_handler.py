from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from a2a.client.errors import A2AClientHTTPError
from a2a.types import AgentCard, Message, Role, Task, TaskState, TaskStatus

from crewai.a2a.updates.polling.handler import PollingHandler


@pytest.fixture
def mock_client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def mock_agent_card() -> AgentCard:
    from a2a.types import AgentCapabilities
    return AgentCard(
        name="Test Agent",
        description="Test description",
        url="http://test.ai",
        version="1.0.0",
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text"],
        default_output_modes=["text"],
        skills=[],
    )


@pytest.fixture
def test_message() -> Message:
    return Message(
        role=Role.user,
        parts=[],
        message_id="test-msg-id",
    )


@pytest.mark.asyncio
async def test_execute_handles_http_error_on_send(
    mock_client, mock_agent_card, test_message
) -> None:
    """Test that PollingHandler.execute handles A2AClientHTTPError when sending message."""
    # Setup mock to raise A2AClientHTTPError during send_message
    error = A2AClientHTTPError(status_code=500, message="Internal Server Error")

    # send_message returns an async iterator
    async def mock_send_message(*args, **kwargs):
        raise error
        yield # Make it a generator

    mock_client.send_message = mock_send_message

    new_messages: list[Message] = []

    with patch("crewai.a2a.updates.polling.handler.crewai_event_bus") as mock_bus:
        result = await PollingHandler.execute(
            client=mock_client,
            message=test_message,
            new_messages=new_messages,
            agent_card=mock_agent_card,
            endpoint="http://test.ai",
            a2a_agent_name="Test Agent"
        )

    # Verify result
    assert result["status"] == TaskState.failed
    assert "HTTP Error 500" in result["error"]

    # Verify message added to history
    assert len(new_messages) == 1
    assert new_messages[0].role == Role.agent
    assert "HTTP Error 500" in new_messages[0].parts[0].root.text

    # Verify events emitted
    # Should emit A2AConnectionErrorEvent and A2AResponseReceivedEvent
    # From send_message_and_get_task_id catch block
    assert mock_bus.emit.call_count == 2

    # Check A2AConnectionErrorEvent
    conn_error_call = mock_bus.emit.call_args_list[0]
    event = conn_error_call[0][1]
    assert event.type == "a2a_connection_error"
    assert event.error_type == "http_error"
    assert event.status_code == 500

    # Check A2AResponseReceivedEvent
    response_call = mock_bus.emit.call_args_list[1]
    event = response_call[0][1]
    assert event.type == "a2a_response_received"
    assert event.status == "failed"


@pytest.mark.asyncio
async def test_execute_handles_http_error_during_polling(
    mock_client, mock_agent_card, test_message
) -> None:
    """Test that PollingHandler.execute handles A2AClientHTTPError during polling."""
    # Mock send_message to return a task ID
    task_id = "test-task-123"
    mock_task = Task(
        id=task_id,
        context_id="ctx-123",
        status=TaskStatus(state=TaskState.submitted)
    )

    async def mock_send_message(*args, **kwargs):
        yield (mock_task, None)

    mock_client.send_message = mock_send_message

    # Mock get_task to raise HTTP error
    error = A2AClientHTTPError(status_code=403, message="Forbidden")
    mock_client.get_task = AsyncMock(side_effect=error)

    new_messages: list[Message] = []

    with patch("crewai.a2a.updates.polling.handler.crewai_event_bus") as mock_bus:
        result = await PollingHandler.execute(
            client=mock_client,
            message=test_message,
            new_messages=new_messages,
            agent_card=mock_agent_card,
            endpoint="http://test.ai",
            a2a_agent_name="Test Agent",
            context_id="ctx-123",
            polling_interval=0.01
        )

    # Verify result
    assert result["status"] == TaskState.failed
    assert "HTTP Error 403" in result["error"]

    # Verify message added to history
    assert len(new_messages) == 1
    assert "HTTP Error 403" in new_messages[0].parts[0].root.text

    # Verify events emitted
    # 1. A2APollingStartedEvent (from PollingHandler.execute)
    # 2. A2AConnectionErrorEvent (from PollingHandler.execute catch block)
    # 3. A2AResponseReceivedEvent (from PollingHandler.execute catch block)
    assert mock_bus.emit.call_count == 3

    # Check A2AConnectionErrorEvent
    conn_error_call = mock_bus.emit.call_args_list[1]
    event = conn_error_call[0][1]
    assert event.type == "a2a_connection_error"
    assert event.error_type == "http_error"
    assert event.status_code == 403
    assert event.operation == "polling"
    assert event.task_id == task_id
    assert event.context_id == "ctx-123"
