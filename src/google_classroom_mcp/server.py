import asyncio
import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional
from pathlib import Path
import io

os.environ['OAUTHLIB_INSECURE_TRANSPORT'] = '1' # This is set to allow the OAuth authentication flow to work on a local machine (localhost) without requiring HTTPS. This is for development purposes.

os.environ['OAUTHLIB_RELAX_TOKEN_SCOPE'] = '1' # This relaxes the strict checking of OAuth scopes, which can sometimes be necessary during development.

import pdfplumber
from dotenv import load_dotenv
from crewai import Agent, Task, Crew
from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload
from mcp.server import Server
from mcp.types import Tool, TextContent
import mcp.server.stdio

load_dotenv()

SCOPES = sorted([
    "https://www.googleapis.com/auth/classroom.courses.readonly",
    "https://www.googleapis.com/auth/classroom.announcements.readonly",
    "https://www.googleapis.com/auth/classroom.coursework.me.readonly",
    "https://www.googleapis.com/auth/classroom.topics.readonly",
    "https://www.googleapis.com/auth/drive.readonly"
])

class AssignmentIntent(BaseModel):
    intent: str = Field(..., description="The primary action. Should be 'solve_assignment'.")
    course_name: str = Field(..., description="The name or code of the course, e.g., 'Thermodynamics' or 'ME 209'.")
    assignment_specifier: str = Field("latest", description="Which assignment to target, e.g., 'latest', or a specific name like 'Assignment #4'.")

class SelectedItem(BaseModel):
    item_id: str = Field(..., description="The unique ID of the selected assignment or announcement.")

class GoogleClassroomMCP:
    def __init__(self, anthropic_api_key: str):
        self.classroom_service = None
        self.drive_service = None
        self.courses = {}
        self.project_root = self._find_project_root()
        self.download_dir = self.project_root / "assignments_storage"
        self.download_dir.mkdir(exist_ok=True)
        
        self.llm = ChatAnthropic(model_name="claude-3-haiku-20240307", temperature=0, api_key="YOUR_API_KEY")
        self._authenticate()
        self._cache_courses()

    def _find_project_root(self):
        current = Path(__file__).resolve().parent
        while current.parent != current:
            if (current / 'pyproject.toml').exists():
                return current
            current = current.parent
        
        if (Path.cwd() / 'pyproject.toml').exists():
            return Path.cwd()
        
        current = Path.cwd()
        while current.parent != current:
            if (current / 'pyproject.toml').exists():
                return current
            current = current.parent
        
        return Path.cwd()

    def _normalize_intent_output(self, raw_output: str) -> dict:
        pattern = r"(\w+)=(?:'|\")([^'\"]+)(?:'|\")"
        matches = re.findall(pattern, raw_output)
        parsed = {k: v for k, v in matches}
        try:
            return AssignmentIntent(**parsed).model_dump()
        except Exception as e:
            print(f"Normalization failed for intent: {e}")
            return {"intent": "error", "message": "Normalization failed"}

    def _normalize_item_selection_output(self, raw_output: str) -> dict:
        pattern = r"(\w+)=(?:'|\")([^'\"]+)(?:'|\")"
        matches = re.findall(pattern, raw_output)
        parsed = {k: v for k, v in matches}
        try:
            return SelectedItem(**parsed).model_dump()
        except Exception as e:
            print(f"Normalization failed for item selection: {e}")
            return {}

    def _analyze_prompt_intent(self, user_prompt: str) -> Dict:
        try:
            agent = Agent(
                role="Classroom Request Analyst",
                goal=f"Analyze the user's request: '{user_prompt}'. Extract the course name and assignment specifier.",
                backstory="You are an expert at understanding user requests for Google Classroom and extracting structured information.",
                llm=self.llm,
                allow_delegation=False
            )
            task = Task(
                description=f"Extract structured info from: '{user_prompt}'",
                expected_output="A single string in the format: intent='value' course_name='value' assignment_specifier='value'",
                agent=agent
            )
            raw_output = str(Crew(agents=[agent], tasks=[task]).kickoff())
            return self._normalize_intent_output(raw_output)
        except Exception as e:
            return {"intent": "error", "message": f"Intent analysis failed: {e}"}

    def _find_course_id_with_agent(self, requested_name: str) -> Optional[str]:
        available_courses = list(self.courses.keys())
        try:
            agent = Agent(
                role="Course Matcher",
                goal=f"Find the best match for the course '{requested_name}' from the provided list.",
                backstory="You are an intelligent assistant that accurately matches user-provided course names to a list of official course titles.",
                llm=self.llm
            )
            task = Task(
                description=f"From this list of courses: {available_courses}, find the single best match for '{requested_name}'.",
                expected_output="The exact name of the best matching course from the list, and nothing else.",
                agent=agent
            )
            matched_name = str(Crew(agents=[agent], tasks=[task]).kickoff())
            return self.courses.get(matched_name.strip().upper())
        except Exception as e:
            print(f"Course finding agent failed: {e}")
            return None

    def _filter_item_with_agent(self, items: List[Dict], specifier: str) -> Optional[Dict]:
        if not items: 
            return None
        item_summaries = [{"id": item.get("id"), "title": item.get("title")} for item in items]
        try:
            agent = Agent(
                role="Assignment Selector",
                goal=f"Select the single most relevant item based on the user's request: '{specifier}'.",
                backstory="You are an expert at identifying the correct assignment or announcement from a list based on user instructions.",
                llm=self.llm
            )
            task = Task(
                description=f"From this list of items: {item_summaries}, select the one that best matches '{specifier}'. Consider keywords like 'latest' or specific titles.",
                expected_output="A single string in the format: item_id='the_actual_id'",
                agent=agent
            )
            raw_output = str(Crew(agents=[agent], tasks=[task]).kickoff())
            normalized_data = self._normalize_item_selection_output(raw_output)
            selected_id = normalized_data.get("item_id")
            if not selected_id: 
                return None
            return next((item for item in items if item.get("id") == selected_id), None)
        except Exception as e:
            print(f"Item filtering agent failed: {e}")
            return None

    def _authenticate(self):
        tokens_path = self.project_root / 'tokens.json'
        credentials_path = self.project_root / 'credentials.json'
        
        print(f"Looking for tokens.json at: {tokens_path}")
        print(f"Looking for credentials.json at: {credentials_path}")
        print(f"Project root: {self.project_root}")
        print(f"Current working directory: {Path.cwd()}")
        
        creds = None
        if tokens_path.exists():
            print("tokens.json found, loading credentials...")
            try:
                creds = Credentials.from_authorized_user_file(str(tokens_path), SCOPES)
            except Exception as e:
                print(f"Error loading tokens.json: {e}")
                creds = None
        else:
            print(f"tokens.json not found at {tokens_path}")
        
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                print("Refreshing expired credentials...")
                try: 
                    creds.refresh(Request())
                    with tokens_path.open("w") as token: 
                        token.write(creds.to_json())
                except Exception as e:
                    print(f"Error refreshing credentials: {e}")
                    creds = None
            
            if not creds:
                if not credentials_path.exists():
                    raise Exception(f"credentials.json not found at {credentials_path}. Please download your Google Cloud credentials file.")
                
                print("Running OAuth flow...")
                flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), SCOPES)
                creds = flow.run_local_server(port=0)
                with tokens_path.open("w") as token: 
                    token.write(creds.to_json())
                print(f"New tokens.json saved at {tokens_path}")
        
        print("Building Google services...")
        self.classroom_service = build('classroom', 'v1', credentials=creds)
        self.drive_service = build('drive', 'v3', credentials=creds)

    def _cache_courses(self):
        try:
            print("Caching courses...")
            results = self.classroom_service.courses().list(pageSize=100).execute()
            courses = results.get('courses', [])
            for course in courses:
                course_name = course.get('name', '').upper()
                course_id = course.get('id', '')
                self.courses[course_name] = course_id
            print(f"Cached {len(self.courses)} courses")
        except Exception as e:
            print(f"Error caching courses: {e}")

    def _read_pdf_content(self, file_path: Path) -> str:
        try:
            with pdfplumber.open(file_path) as pdf:
                return "".join(page.extract_text() or "" for page in pdf.pages).strip()
        except Exception as e:
            return f"Error reading PDF: {e}"

    def _process_drive_material(self, material: Dict) -> Dict:
        if 'driveFile' not in material: 
            return {}
        
        drive_file = material['driveFile']['driveFile']
        file_id = drive_file.get('id')
        title = drive_file.get('title', 'Untitled')
        link = drive_file.get('alternateLink')
        
        info = {
            'type': 'drive_file', 
            'title': title, 
            'url': link, 
            'content': ''
        }
        
        try:
            request = self.drive_service.files().get_media(fileId=file_id)
            fh = io.BytesIO()
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while not done: 
                _, done = downloader.next_chunk()
            
            save_path = self.download_dir / title
            with save_path.open('wb') as f: 
                f.write(fh.getvalue())
            
            info['local_path'] = str(save_path)
            
            if title.lower().endswith('.pdf'):
                info['content'] = self._read_pdf_content(save_path)
            else:
                info['content'] = f"Downloaded to {save_path}. Cannot read content."
                
        except Exception as e:
            info['content'] = f"Failed to download/process: {e}"
        
        return info

    def get_all_items_for_course(self, course_id: str) -> List[Dict]:
        all_items = []
        
        for item_type in ['courseWork', 'announcements']:
            try:
                api_call = getattr(self.classroom_service.courses(), item_type)().list
                page_token = None
                
                while True:
                    response = api_call(courseId=course_id, pageToken=page_token, pageSize=50).execute()
                    items = response.get(item_type, [])
                    
                    for item in items:
                        item['item_type'] = item_type
                        if item_type == 'announcements':
                            item['title'] = item.get('text', 'Announcement')
                            item['description'] = item.get('text', '')
                        all_items.append(item)
                    
                    page_token = response.get('nextPageToken')
                    if not page_token: 
                        break
                        
            except Exception as e:
                print(f"Error fetching {item_type}: {e}")
        
        all_items.sort(key=lambda x: x.get('creationTime', ''), reverse=True)
        return all_items

    async def solve_assignment(self, user_prompt: str) -> Dict[str, Any]:
        try:
            intent = self._analyze_prompt_intent(user_prompt)
            if intent.get("intent") in ["error", "unknown"]:
                return {
                    "success": False, 
                    "error": "Could not understand the request.", 
                    "details": intent
                }

            course_name = intent.get('course_name')
            specifier = intent.get('assignment_specifier')

            course_id = self._find_course_id_with_agent(course_name)
            if not course_id:
                return {
                    "success": False, 
                    "error": f"Agent could not find a match for course '{course_name}'.",
                    "available_courses": list(self.courses.keys())
                }

            all_items = self.get_all_items_for_course(course_id)
            if not all_items:
                return {
                    "success": False, 
                    "error": f"No items found for the matched course."
                }

            target_item = self._filter_item_with_agent(all_items, specifier)
            if not target_item:
                return {
                    "success": False, 
                    "error": f"Agent could not find an item matching '{specifier}'.",
                    "available_items": [item.get('title', 'Untitled') for item in all_items[:5]]
                }

            processed_materials = []
            for material in target_item.get('materials', []):
                processed = self._process_drive_material(material)
                if processed:
                    processed_materials.append(processed)

            return {
                "success": True,
                "course_name": course_name,
                "course_id": course_id,
                "item_type": target_item.get("item_type"),
                "item_id": target_item.get("id"),
                "title": target_item.get("title"),
                "description": target_item.get("description", ""),
                "due_date": str(target_item.get("dueDate", "N/A")),
                "creation_time": target_item.get("creationTime", ""),
                "materials": processed_materials,
                "total_items_found": len(all_items)
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Unexpected error: {str(e)}"
            }


app = Server("google-classroom-agentic-mcp")

ANTHROPIC_API_KEY = "YOUR_API_KEY"
if not ANTHROPIC_API_KEY:
    raise ValueError("CLAUDE_API_KEY not found in environment variables. Please add it to your .env file.")

classroom_client = GoogleClassroomMCP(anthropic_api_key=ANTHROPIC_API_KEY)

@app.list_tools()
async def list_tools() -> List[Tool]:
    return [Tool(
        name="solve_assignment",
        description="Analyzes a prompt, fetches a specific assignment/announcement from Google Classroom, processes materials, and returns a structured data package.",
        inputSchema={
            "type": "object",
            "properties": {
                "user_prompt": {
                    "type": "string", 
                    "description": "The user's natural language request."
                }
            },
            "required": ["user_prompt"]
        }
    )]

@app.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]) -> List[TextContent]:
    if name == "solve_assignment":
        user_prompt = arguments.get("user_prompt", "")
        result = await classroom_client.solve_assignment(user_prompt)
        return [TextContent(type="text", text=json.dumps(result, indent=2, default=str))]
    
    return [TextContent(type="text", text=f"Unknown tool: {name}")]

async def main():
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())