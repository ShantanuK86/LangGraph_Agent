# LangGraph Multi-Agent System Setup Guide

## 📋 Overview

This guide provides complete setup instructions for a LangGraph multi-agent system with a single orchestrator and multiple specialist agents using Google Gemini API. The system uses a node-based architecture where an orchestrator coordinates four specialized agents running on the same level.

## 🏗️ Architecture

### Core Components

1. **Single Orchestrator**: Central coordinator that analyzes queries and routes to appropriate agents
2. **Four Specialist Agents** (same level):
   - **Research Agent**: Handles web search and information gathering
   - **Data Analyst Agent**: Processes data analysis and metrics
   - **Content Creator Agent**: Generates various types of content
   - **Planning Agent**: Creates strategic plans and roadmaps
3. **Shared State**: Maintains context across all nodes
4. **Node Structure**: Each agent is a separate node in the LangGraph StateGraph

## 🛠️ Installation

### Prerequisites

- Python 3.10 or higher
- Google Gemini API key
- Terminal/Command prompt access

### Step 1: Install Required Packages

```bash
pip install langgraph langchain langchain-google-genai python-dotenv
```

### Step 2: Get Gemini API Key

1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Click "Get API Key" 
3. Create a new API key
4. Copy the generated key

### Step 3: Environment Setup

#### Option A: Environment Variable
```bash
export GOOGLE_API_KEY="your-api-key-here"
```

#### Option B: .env File
Create a `.env` file in your project directory:
```
GOOGLE_API_KEY=your-api-key-here
```

## 📁 Project Structure

```
langgraph-multi-agent/
├── langgraph-multi-agent.py    # Main system code
├── .env                        # Environment variables
├── requirements.txt            # Dependencies
└── README.md                   # This guide
```

## 🚀 Usage

### Basic Usage

```python
from langgraph-multi-agent import run_multi_agent_system

# Process a single query
result = run_multi_agent_system("Research the latest AI trends for 2024")
print(result)
```

### Running the Demo

```bash
python langgraph-multi-agent.py --mode demo
```

### Interactive Mode

```bash
python langgraph-multi-agent.py --mode interactive
```

### Single Query Mode

```bash
python langgraph-multi-agent.py --mode single --query "Analyze our Q3 sales performance"
```

## 📊 Example Queries

### Research Agent Triggers
- "Research the latest trends in artificial intelligence"
- "Find information about quantum computing advances"
- "Search for market analysis on electric vehicles"

### Data Analyst Agent Triggers  
- "Analyze the performance metrics of our sales data"
- "Review the statistics from our user engagement"
- "Process the numerical data from last quarter"

### Content Creator Agent Triggers
- "Write a blog post about machine learning benefits"
- "Create a professional article on cybersecurity"
- "Generate marketing content for our new product"

### Planning Agent Triggers
- "Plan a roadmap for AI implementation"
- "Create a strategy for digital transformation" 
- "Organize a timeline for project deployment"

## 🔧 Configuration Options

### Model Configuration

```python
# Different temperature settings per agent type
research_model = ChatGoogleGenerativeAI(
    model="gemini-pro",
    temperature=0.3,  # Low for factual research
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

content_model = ChatGoogleGenerativeAI(
    model="gemini-pro", 
    temperature=0.7,  # Higher for creative content
    google_api_key=os.getenv("GOOGLE_API_KEY")
)
```

### State Schema Customization

```python
class CustomMultiAgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    current_agent: str
    priority: str  # Add priority levels
    deadline: str  # Add deadline tracking
    custom_data: Dict[str, Any]  # Custom fields
```

## 🔀 Routing Logic

The orchestrator uses keyword-based routing:

```python
def orchestrator_node(state: MultiAgentState, config: RunnableConfig):
    content = last_message.content.lower()
    
    # Routing decisions based on keywords
    if any(keyword in content for keyword in ["research", "search", "find"]):
        routing_decision = "research_agent"
    elif any(keyword in content for keyword in ["analyze", "data", "metrics"]):
        routing_decision = "data_analyst_agent"
    # ... additional routing logic
```

## 🛡️ Error Handling

### Common Issues and Solutions

#### 1. API Key Not Set
```
Error: Please set your GOOGLE_API_KEY environment variable
```
**Solution**: Set the environment variable or create a .env file

#### 2. Import Errors
```
ModuleNotFoundError: No module named 'langgraph'
```
**Solution**: Install required packages: `pip install langgraph langchain langchain-google-genai`

#### 3. Rate Limiting
```
Error: API rate limit exceeded
```
**Solution**: Implement retry logic or reduce request frequency

## 📈 Monitoring and Debugging

### Enable LangSmith Tracing (Optional)

```python
import os
os.environ["LANGSMITH_API_KEY"] = "your-langsmith-key"
os.environ["LANGSMITH_TRACING"] = "true"
```

### Debug Mode

```python
# Enable verbose logging
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 🔧 Customization

### Adding New Agents

1. **Create Agent Tools**
```python
@tool
def new_agent_tool(input_data: str) -> str:
    # Your tool logic here
    return processed_result
```

2. **Create Agent Node**
```python
def new_agent_node(state: MultiAgentState, config: RunnableConfig):
    model = ChatGoogleGenerativeAI(model="gemini-pro")
    agent = create_react_agent(model, tools=[new_agent_tool])
    # Process and return updated state
```

3. **Update Routing Logic**
```python
# Add to orchestrator_node function
elif any(keyword in content for keyword in ["new", "special"]):
    routing_decision = "new_agent"
```

4. **Add to Graph**
```python
workflow.add_node("new_agent", new_agent_node)
workflow.add_conditional_edges(
    "orchestrator",
    route_to_agent,
    {"new_agent": "new_agent", ...}
)
```

### Custom Tools Integration

```python
# Example: Real web search integration
@tool 
def real_web_search(query: str) -> str:
    from tavily import TavilyClient
    client = TavilyClient(api_key="your-tavily-key")
    results = client.search(query=query, search_depth="advanced")
    return str(results)
```

## 🚦 Production Considerations

### Performance Optimization

1. **Connection Pooling**: Configure HTTP connection pools for Gemini API
2. **Caching**: Implement response caching for repeated queries  
3. **Batch Processing**: Process multiple queries in batches
4. **Async Execution**: Use async/await for concurrent processing

### Security

1. **API Key Management**: Use secure secret management systems
2. **Input Validation**: Sanitize user inputs before processing
3. **Rate Limiting**: Implement client-side rate limiting
4. **Logging**: Secure logging without exposing sensitive data

### Scaling

1. **Distributed Deployment**: Deploy agents as separate microservices
2. **Load Balancing**: Distribute requests across multiple instances
3. **Database Integration**: Use persistent storage for state management
4. **Monitoring**: Implement comprehensive monitoring and alerting

## 📚 Advanced Features

### Human-in-the-Loop

```python
# Add approval step before agent execution
def human_approval_node(state: MultiAgentState):
    # Pause for human input
    approval = input(f"Approve routing to {state['routing_decision']}? (y/n): ")
    if approval.lower() != 'y':
        return {"routing_decision": "END"}
    return state
```

### Multi-step Workflows

```python
# Chain multiple agents for complex tasks
workflow.add_edge("research_agent", "data_analyst_agent")  # Research → Analysis
workflow.add_edge("data_analyst_agent", "content_creator_agent")  # Analysis → Content
```

### Memory Integration

```python
from langmem import InMemoryStore

# Long-term memory across sessions
memory_store = InMemoryStore()
app = workflow.compile(
    checkpointer=InMemorySaver(),
    store=memory_store
)
```

## 🧪 Testing

### Unit Tests

```python
import unittest

class TestMultiAgentSystem(unittest.TestCase):
    def test_orchestrator_routing(self):
        state = {"messages": [HumanMessage(content="research AI trends")]}
        result = orchestrator_node(state, {})
        self.assertEqual(result["routing_decision"], "research_agent")
    
    def test_agent_execution(self):
        # Test individual agent functionality
        pass
```

### Integration Tests

```python
def test_full_workflow():
    query = "Research and analyze AI market trends"
    result = run_multi_agent_system(query)
    assert "research" in result["completed_tasks"]
    assert len(result["messages"]) > 1
```

## 📖 Additional Resources

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Gemini API Documentation](https://ai.google.dev/docs)
- [LangChain Google Integration](https://python.langchain.com/docs/integrations/chat/google_generative_ai/)
- [Multi-Agent Patterns](https://langchain-ai.github.io/langgraph/tutorials/multi_agent/)

## 💡 Tips and Best Practices

1. **Start Simple**: Begin with basic routing logic and gradually add complexity
2. **Monitor Performance**: Track response times and API usage
3. **Test Thoroughly**: Test each agent individually before integration
4. **Use Appropriate Temperatures**: Lower for factual tasks, higher for creative tasks
5. **Handle Errors Gracefully**: Implement comprehensive error handling
6. **Document Everything**: Maintain clear documentation for maintenance

## 🤝 Support

For issues and questions:
- Check the error handling section above
- Review LangGraph documentation
- Verify API key configuration
- Test with simple queries first

This setup provides a robust foundation for building sophisticated multi-agent AI systems using LangGraph and Google Gemini API.