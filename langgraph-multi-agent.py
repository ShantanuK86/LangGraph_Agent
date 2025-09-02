# LangGraph Multi-Agent System with Single Orchestrator
# Using Gemini API and Node Structure

import os
import asyncio
from typing import TypedDict, Annotated, Sequence, List, Dict, Any
from typing_extensions import TypedDict
import operator
from datetime import datetime

# LangChain and LangGraph imports
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

# Set up your Gemini API key
# os.environ["GOOGLE_API_KEY"] = "your-gemini-api-key-here"

# ====================
# SHARED STATE DEFINITION
# ====================

class MultiAgentState(TypedDict):
    """
    Shared state that flows through all nodes in the multi-agent system
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]
    current_agent: str
    task_description: str
    results: Dict[str, Any]
    routing_decision: str
    step_count: int
    completed_tasks: List[str]

# ====================
# INDIVIDUAL AGENT TOOLS
# ====================

@tool
def research_web_search(query: str) -> str:
    """
    Simulate web search for research purposes
    Args:
        query: The search query
    Returns:
        Mock search results
    """
    # In real implementation, use actual search API like Tavily or SerpAPI
    mock_results = {
        "AI trends": "Latest AI trends include multimodal models, agent systems, and improved reasoning capabilities.",
        "market analysis": "Current market shows strong growth in AI sector with focus on enterprise applications.",
        "technology news": "Recent technology developments include advances in LLMs and autonomous systems."
    }
    
    for key in mock_results:
        if key.lower() in query.lower():
            return f"Search results for '{query}': {mock_results[key]}"
    
    return f"Search results for '{query}': General information about the topic with relevant data and insights."

@tool
def data_analysis_tool(data: str) -> str:
    """
    Analyze data and provide insights
    Args:
        data: Data to analyze
    Returns:
        Analysis results
    """
    # Simulate data analysis
    if "sales" in data.lower():
        return "Sales data analysis: Upward trend observed with 15% growth quarter-over-quarter."
    elif "performance" in data.lower():
        return "Performance metrics analysis: System efficiency improved by 12% with optimizations."
    else:
        return f"Data analysis completed for: {data}. Key patterns and insights identified."

@tool
def content_generation_tool(topic: str, style: str = "professional") -> str:
    """
    Generate content on a given topic
    Args:
        topic: Content topic
        style: Writing style (professional, casual, technical)
    Returns:
        Generated content
    """
    styles = {
        "professional": f"Professional analysis of {topic} with structured insights and recommendations.",
        "casual": f"Here's a friendly overview of {topic} that's easy to understand and engaging.",
        "technical": f"Technical documentation for {topic} with detailed specifications and implementation details."
    }
    
    return styles.get(style, f"Content generated for {topic} in {style} style.")

@tool
def task_planning_tool(objective: str) -> str:
    """
    Create a task plan for achieving an objective
    Args:
        objective: The main objective to plan for
    Returns:
        Task plan
    """
    return f"""
    Task Plan for: {objective}
    
    1. Analysis Phase: Break down requirements and identify key components
    2. Research Phase: Gather necessary information and resources
    3. Implementation Phase: Execute planned actions step by step
    4. Review Phase: Validate results and make adjustments
    5. Completion Phase: Finalize deliverables and documentation
    
    Timeline: Estimated 3-5 working days depending on complexity.
    """

# ====================
# INDIVIDUAL AGENTS
# ====================

def create_research_agent(model):
    """Create a research-specialized agent"""
    research_agent = create_react_agent(
        model,
        tools=[research_web_search],
        name="research_agent",
        prompt=(
            "You are a Research Agent specialist. Your role is to:\n"
            "- Conduct thorough research on topics\n"
            "- Use web search tools to gather information\n"
            "- Provide comprehensive research findings\n"
            "- Cite sources when possible\n"
            "Always use the research_web_search tool for gathering information.\n"
            "Be thorough and analytical in your responses."
        )
    )
    return research_agent

def create_data_analyst_agent(model):
    """Create a data analysis specialist agent"""
    data_analyst_agent = create_react_agent(
        model,
        tools=[data_analysis_tool],
        name="data_analyst_agent", 
        prompt=(
            "You are a Data Analyst Agent specialist. Your role is to:\n"
            "- Analyze data and identify patterns\n"
            "- Provide statistical insights\n"
            "- Create data-driven recommendations\n"
            "- Interpret metrics and KPIs\n"
            "Always use the data_analysis_tool for analyzing data.\n"
            "Focus on quantitative insights and evidence-based conclusions."
        )
    )
    return data_analyst_agent

def create_content_creator_agent(model):
    """Create a content creation specialist agent"""
    content_creator_agent = create_react_agent(
        model,
        tools=[content_generation_tool],
        name="content_creator_agent",
        prompt=(
            "You are a Content Creator Agent specialist. Your role is to:\n"
            "- Generate high-quality content\n"
            "- Adapt writing style to requirements\n"
            "- Create engaging and informative material\n"
            "- Ensure content is well-structured\n"
            "Always use the content_generation_tool for creating content.\n"
            "Pay attention to tone, style, and audience needs."
        )
    )
    return content_creator_agent

def create_planning_agent(model):
    """Create a task planning specialist agent"""
    planning_agent = create_react_agent(
        model,
        tools=[task_planning_tool],
        name="planning_agent",
        prompt=(
            "You are a Planning Agent specialist. Your role is to:\n"
            "- Create detailed task plans\n"
            "- Break down complex objectives\n"
            "- Estimate timelines and resources\n"
            "- Identify dependencies and risks\n"
            "Always use the task_planning_tool for creating plans.\n"
            "Think strategically and consider all aspects of implementation."
        )
    )
    return planning_agent

# ====================
# ORCHESTRATOR NODE
# ====================

def orchestrator_node(state: MultiAgentState, config: RunnableConfig) -> MultiAgentState:
    """
    Central orchestrator that determines which agent should handle the current task
    """
    messages = state["messages"]
    last_message = messages[-1] if messages else None
    
    if not last_message:
        return {
            "routing_decision": "END",
            "current_agent": "orchestrator"
        }
    
    # Simple routing logic based on message content
    content = last_message.content.lower()
    
    # Determine which agent should handle the request
    if any(keyword in content for keyword in ["research", "search", "find", "investigate", "study"]):
        routing_decision = "research_agent"
    elif any(keyword in content for keyword in ["analyze", "data", "metrics", "statistics", "numbers"]):
        routing_decision = "data_analyst_agent"
    elif any(keyword in content for keyword in ["write", "create", "content", "article", "blog", "document"]):
        routing_decision = "content_creator_agent"
    elif any(keyword in content for keyword in ["plan", "strategy", "organize", "schedule", "roadmap"]):
        routing_decision = "planning_agent"
    else:
        # Default to research for general questions
        routing_decision = "research_agent"
    
    # Add orchestrator message explaining the routing decision
    orchestrator_message = AIMessage(
        content=f"🤖 Orchestrator: Routing your request to the {routing_decision.replace('_', ' ').title()} for specialized handling.",
        name="orchestrator"
    )
    
    return {
        "messages": [orchestrator_message],
        "routing_decision": routing_decision,
        "current_agent": "orchestrator",
        "step_count": state.get("step_count", 0) + 1
    }

# ====================
# AGENT WRAPPER NODES
# ====================

def research_agent_node(state: MultiAgentState, config: RunnableConfig) -> MultiAgentState:
    """Research agent node wrapper"""
    # Initialize Gemini model
    model = ChatGoogleGenerativeAI(
        model="gemini-pro",
        temperature=0.3,
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )
    
    # Create the research agent
    research_agent = create_research_agent(model)
    
    # Execute the agent
    result = research_agent.invoke({
        "messages": state["messages"]
    }, config)
    
    # Update completed tasks
    completed_tasks = state.get("completed_tasks", [])
    completed_tasks.append("research")
    
    return {
        "messages": result["messages"],
        "results": {**state.get("results", {}), "research": "completed"},
        "current_agent": "research_agent",
        "completed_tasks": completed_tasks,
        "step_count": state.get("step_count", 0) + 1
    }

def data_analyst_node(state: MultiAgentState, config: RunnableConfig) -> MultiAgentState:
    """Data analyst agent node wrapper"""
    model = ChatGoogleGenerativeAI(
        model="gemini-pro",
        temperature=0.2,
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )
    
    data_analyst_agent = create_data_analyst_agent(model)
    
    result = data_analyst_agent.invoke({
        "messages": state["messages"]
    }, config)
    
    completed_tasks = state.get("completed_tasks", [])
    completed_tasks.append("data_analysis")
    
    return {
        "messages": result["messages"],
        "results": {**state.get("results", {}), "data_analysis": "completed"},
        "current_agent": "data_analyst_agent",
        "completed_tasks": completed_tasks,
        "step_count": state.get("step_count", 0) + 1
    }

def content_creator_node(state: MultiAgentState, config: RunnableConfig) -> MultiAgentState:
    """Content creator agent node wrapper"""
    model = ChatGoogleGenerativeAI(
        model="gemini-pro",
        temperature=0.7,
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )
    
    content_creator_agent = create_content_creator_agent(model)
    
    result = content_creator_agent.invoke({
        "messages": state["messages"]
    }, config)
    
    completed_tasks = state.get("completed_tasks", [])
    completed_tasks.append("content_creation")
    
    return {
        "messages": result["messages"],
        "results": {**state.get("results", {}), "content_creation": "completed"},
        "current_agent": "content_creator_agent",
        "completed_tasks": completed_tasks,
        "step_count": state.get("step_count", 0) + 1
    }

def planning_node(state: MultiAgentState, config: RunnableConfig) -> MultiAgentState:
    """Planning agent node wrapper"""
    model = ChatGoogleGenerativeAI(
        model="gemini-pro",
        temperature=0.4,
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )
    
    planning_agent = create_planning_agent(model)
    
    result = planning_agent.invoke({
        "messages": state["messages"]
    }, config)
    
    completed_tasks = state.get("completed_tasks", [])
    completed_tasks.append("planning")
    
    return {
        "messages": result["messages"],
        "results": {**state.get("results", {}), "planning": "completed"},
        "current_agent": "planning_agent",
        "completed_tasks": completed_tasks,
        "step_count": state.get("step_count", 0) + 1
    }

# ====================
# CONDITIONAL ROUTING FUNCTION
# ====================

def route_to_agent(state: MultiAgentState) -> str:
    """
    Conditional edge function that determines next node based on orchestrator decision
    """
    routing_decision = state.get("routing_decision", "END")
    return routing_decision

# ====================
# MULTI-AGENT GRAPH CONSTRUCTION
# ====================

def create_multi_agent_graph():
    """
    Create the complete multi-agent graph with orchestrator
    """
    # Initialize the StateGraph
    workflow = StateGraph(MultiAgentState)
    
    # Add all nodes
    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("research_agent", research_agent_node)
    workflow.add_node("data_analyst_agent", data_analyst_node)
    workflow.add_node("content_creator_agent", content_creator_node)
    workflow.add_node("planning_agent", planning_node)
    
    # Set entry point
    workflow.add_edge(START, "orchestrator")
    
    # Add conditional routing from orchestrator to agents
    workflow.add_conditional_edges(
        "orchestrator",
        route_to_agent,
        {
            "research_agent": "research_agent",
            "data_analyst_agent": "data_analyst_agent", 
            "content_creator_agent": "content_creator_agent",
            "planning_agent": "planning_agent",
            "END": END
        }
    )
    
    # All agents return to END after completion
    workflow.add_edge("research_agent", END)
    workflow.add_edge("data_analyst_agent", END)
    workflow.add_edge("content_creator_agent", END)
    workflow.add_edge("planning_agent", END)
    
    # Compile the graph
    return workflow.compile(checkpointer=InMemorySaver())

# ====================
# MAIN EXECUTION FUNCTIONS
# ====================

def run_multi_agent_system(query: str, thread_id: str = "default") -> Dict[str, Any]:
    """
    Execute the multi-agent system with a given query
    """
    # Create the multi-agent graph
    app = create_multi_agent_graph()
    
    # Configuration for the run
    config = {"configurable": {"thread_id": thread_id}}
    
    # Initial state
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "current_agent": "orchestrator",
        "task_description": query,
        "results": {},
        "routing_decision": "",
        "step_count": 0,
        "completed_tasks": []
    }
    
    # Execute the workflow
    result = app.invoke(initial_state, config)
    
    return result

async def run_multi_agent_system_async(query: str, thread_id: str = "default") -> Dict[str, Any]:
    """
    Asynchronous execution of the multi-agent system
    """
    app = create_multi_agent_graph()
    config = {"configurable": {"thread_id": thread_id}}
    
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "current_agent": "orchestrator",
        "task_description": query,
        "results": {},
        "routing_decision": "",
        "step_count": 0,
        "completed_tasks": []
    }
    
    result = await app.ainvoke(initial_state, config)
    return result

def stream_multi_agent_system(query: str, thread_id: str = "default"):
    """
    Stream the execution of the multi-agent system
    """
    app = create_multi_agent_graph()
    config = {"configurable": {"thread_id": thread_id}}
    
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "current_agent": "orchestrator", 
        "task_description": query,
        "results": {},
        "routing_decision": "",
        "step_count": 0,
        "completed_tasks": []
    }
    
    for chunk in app.stream(initial_state, config):
        yield chunk

# ====================
# EXAMPLE USAGE AND TESTING
# ====================

def demo_multi_agent_system():
    """
    Demonstration of the multi-agent system with various queries
    """
    print("🚀 LangGraph Multi-Agent System Demo")
    print("=" * 50)
    
    # Test queries for different agents
    test_queries = [
        "Research the latest trends in artificial intelligence for 2024",
        "Analyze the performance metrics of our Q3 sales data", 
        "Create a professional blog post about machine learning benefits",
        "Plan a roadmap for implementing a new AI system in our company"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n🔍 Test Query {i}: {query}")
        print("-" * 60)
        
        try:
            result = run_multi_agent_system(query, thread_id=f"demo_{i}")
            
            # Display results
            print(f"✅ Execution completed!")
            print(f"🤖 Final Agent: {result.get('current_agent', 'N/A')}")
            print(f"📊 Steps taken: {result.get('step_count', 0)}")
            print(f"✔️ Completed tasks: {', '.join(result.get('completed_tasks', []))}")
            
            # Show the final response
            messages = result.get('messages', [])
            if messages:
                final_message = messages[-1]
                print(f"📝 Final Response: {final_message.content[:200]}...")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
    
    print("\n🎉 Demo completed!")

def interactive_multi_agent_system():
    """
    Interactive session with the multi-agent system
    """
    print("🤖 Interactive Multi-Agent System")
    print("Type 'quit' to exit, 'help' for commands")
    print("=" * 50)
    
    app = create_multi_agent_graph()
    session_id = f"interactive_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    while True:
        try:
            user_input = input("\n🗣️ Your query: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("👋 Goodbye!")
                break
            elif user_input.lower() == 'help':
                print("Available commands:")
                print("- 'quit', 'exit', 'bye': Exit the system")
                print("- 'help': Show this help message")
                print("- Any other text: Process as query")
                continue
            elif not user_input:
                continue
            
            print("\n🔄 Processing your request...")
            
            # Stream the response for real-time feedback
            for chunk in stream_multi_agent_system(user_input, session_id):
                node_name = list(chunk.keys())[0]
                node_state = chunk[node_name]
                
                if 'messages' in node_state:
                    messages = node_state['messages']
                    if messages:
                        latest_message = messages[-1]
                        print(f"📡 {node_name}: {latest_message.content}")
        
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}")

# ====================
# MAIN ENTRY POINT
# ====================

if __name__ == "__main__":
    # Check if API key is set
    if not os.getenv("GOOGLE_API_KEY"):
        print("⚠️  Please set your GOOGLE_API_KEY environment variable")
        print("You can get your API key from: https://makersuite.google.com/app/apikey")
        exit(1)
    
    import argparse
    
    parser = argparse.ArgumentParser(description="LangGraph Multi-Agent System")
    parser.add_argument("--mode", choices=["demo", "interactive", "single"], 
                       default="demo", help="Execution mode")
    parser.add_argument("--query", type=str, help="Single query to process")
    
    args = parser.parse_args()
    
    if args.mode == "demo":
        demo_multi_agent_system()
    elif args.mode == "interactive":
        interactive_multi_agent_system()
    elif args.mode == "single" and args.query:
        result = run_multi_agent_system(args.query)
        print(f"Result: {result}")
    else:
        print("Invalid arguments. Use --help for usage information.")


# ====================
# INSTALLATION AND SETUP INSTRUCTIONS
# ====================

"""
Installation Requirements:
------------------------

pip install langgraph langchain langchain-google-genai python-dotenv

Environment Setup:
-----------------

1. Get your Gemini API key from: https://makersuite.google.com/app/apikey
2. Set the environment variable:
   export GOOGLE_API_KEY="your-api-key-here"
   
   Or create a .env file:
   GOOGLE_API_KEY=your-api-key-here

Usage Examples:
--------------

1. Demo mode (default):
   python langgraph-multi-agent.py --mode demo

2. Interactive mode:
   python langgraph-multi-agent.py --mode interactive

3. Single query:
   python langgraph-multi-agent.py --mode single --query "Research AI trends"

Architecture Overview:
---------------------

This multi-agent system uses LangGraph's StateGraph to create a workflow where:

1. **Orchestrator Node**: Central coordinator that analyzes incoming queries and 
   routes them to the most appropriate specialist agent.

2. **Specialist Agents**: Four specialized agents running on the same level:
   - Research Agent: Handles research and information gathering
   - Data Analyst Agent: Processes data analysis tasks  
   - Content Creator Agent: Generates various types of content
   - Planning Agent: Creates strategic plans and roadmaps

3. **Node Structure**: Each agent is implemented as a separate node in the graph,
   allowing for parallel execution and clear separation of concerns.

4. **State Management**: Shared state flows through all nodes, maintaining
   context and results throughout the workflow.

5. **Conditional Routing**: The orchestrator uses conditional edges to 
   dynamically route requests based on query content analysis.

Key Features:
------------

- ✅ Single orchestrator with multiple specialist agents
- ✅ Node-based architecture using LangGraph StateGraph
- ✅ Gemini API integration with different temperature settings per agent
- ✅ Shared state management across all nodes
- ✅ Conditional routing based on query analysis
- ✅ Memory persistence using InMemorySaver
- ✅ Streaming support for real-time responses
- ✅ Async execution capabilities
- ✅ Interactive and demo modes
- ✅ Comprehensive error handling

The system demonstrates enterprise-ready multi-agent orchestration patterns
suitable for complex AI workflows and task delegation scenarios.
"""