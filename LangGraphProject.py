import os
from typing import TypedDict, List, Dict, Annotated
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command 
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
load_dotenv() 

class PlanerState(TypedDict):
    messages: list
    tasks: List[str]
    details: Dict[str, dict]
    followup_complete: bool

LLM = GoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

conversation_history=[SystemMessage(content="You are a helpful daily task planer.")]
def greet_node(state: PlanerState) -> PlanerState:
    tasks = state.get("tasks", [])
    return {"messages": conversation_history + [AIMessage(content="Hello! What tasks do you want to accomplish today?")]}

def details(state: PlanerState) -> PlanerState:
    tasks = state.get("tasks", [])
    details = {}
    for task in tasks:
        prompt = f"Provide detailed steps to accomplish the task: {task}"
        response = LLM.invoke(prompt)
        details[task] = response
    return {"details": {}}
def finalize_plan(state: PlanerState) -> PlanerState:
    tasks = state.get("tasks", [])
    details = state.get("details", {})
    prompt = f"""You have planned the following tasks for today: {tasks}
 Provide a summary of the plan with details: """
    response = LLM.invoke(prompt)
    return {"messages": [AIMessage(content=response)]}
def save_plan(state: PlanerState) -> PlanerState:
    tasks = state.get("tasks", [])
    details = state.get("details", {})
    prompt = f"""You have completed planning the following tasks for today: {tasks} """
    response = LLM.invoke(prompt)
    return {}
memory= MemorySaver()
builder = StateGraph(PlanerState)
builder.add_node("greet", greet_node)
builder.add_node("details", details)
builder.add_node("finalize_plan", finalize_plan)
builder.add_node("save_plan", save_plan)
builder.add_edge(START, "greet")
builder.add_edge("greet", "details")
builder.add_edge("details", "finalize_plan")
builder.add_edge("finalize_plan", "save_plan")
builder.add_edge("save_plan", END)
graph = builder.compile(checkpointer=memory)
user_tasks = input("Enter your tasks separated by commas: ")
tasks_list = [t.strip() for t in user_tasks.split(",") if t.strip()]
state = graph.invoke(
    {"tasks": tasks_list, "details": {}},
    config={"configurable": {"thread_id": "daily_planner"}}
)

for task in state["tasks"]:
    ask_plan = input(f"If you need to exit, enter 'end'. Please provide details for the task '{task}': {state['details'].get(task, '')}\n")
    if ask_plan.lower() == "end":
        print("Exiting the task planner.")
        break
    else:
        state["details"][task] = ask_plan
        print(f"Details for task '{task}': {state['details'][task]}")





