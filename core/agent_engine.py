# I created a reusable AgentEngine class to separate the common agent execution logic from agent-
# specific instructions and tools. This improves modularity, maintainability, scalability and code reusability.
import time
from google.genai import types


class AgentEngine:
# Humne class isliye banayi kyunki future mein hume 10 different agents banane hain.

# Agar har agent ke liye poora execution loop dobara likhenge toh code duplication hoga.

# Isliye ek common engine banaya, jisme different tools, instructions aur models pass karke different agents create kar sakte hain.
    def __init__(
        self,
        client,
        model,
        tools,
        instructions,
        max_steps=10
    ):

        self.client = client
        self.model = model
        self.max_steps = max_steps

        # Function registry
        # A function registry is a mapping between function names and their corresponding executable function objects. 
        # It enables dynamic tool selection and restricts execution to explicitly registered tools.
        self.tool_registry = {
            tool.__name__: tool
            for tool in tools
        }

        # Disable automatic tool execution
        # Interview question: Why did you use manual function calling instead of automatic function calling?
        # Answer: I used manual function calling to gain explicit control over tool selection handling, 
        # argument validation, execution, error handling, state management and observability. 
        # This provides greater flexibility when developing complex agent workflows.
        self.config = types.GenerateContentConfig(
            system_instruction=instructions,
            tools=tools,
            automatic_function_calling=
                types.AutomaticFunctionCallingConfig(
                    disable=True
                )
        )
# Interview question: How do you prevent your agent from executing unauthorized functions?
# Answer: I maintain an explicit registry of authorized tools. Before executing a function, 
# the engine checks whether the requested function exists in the registry. Unregistered functions are rejected.
# Registry alone complete security provide nahi karti. Registered tools ke permissions 
# aur arguments bhi validate karne padte hain.
    def execute_tool(self, name, arguments):

        # Check if the tool is registered
        if name not in self.tool_registry:
            return {"error": "Tool not registered"}
# Interview question: What happens if a tool execution fails?
# Answer: The execution engine catches tool exceptions and returns a structured error response
# to the LLM. The model can then attempt a correction or inform the user about the failure.
        try:
            function = self.tool_registry[name]

            result = function(**arguments)

            return {"result": result}

        except Exception as error:
            return {"error": str(error)}

    def run(self, question):

        start_time = time.perf_counter()
        total_tokens = 0

        # Initialize agent state
        # Interview question: How do you maintain state in your AI agent?
        # Answer: I maintain the execution state in a list of structured content objects. 
        # It stores the original user request, model-generated function calls and corresponding tool responses. 
        # The accumulated state is passed to the model during subsequent iterations.
        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=question
                    )
                ]
            )
        ]

        # Agent execution loop
#         Why is max_steps=10 required?
# Agar agent continuously tools call karta rahe toh infinite loop ho sakta hai.
# Iske consequences:
# - Excessive token consumption.
# - High API cost.
# - Increased latency.
# - API quota exhaustion.
# Isliye humne maximum model iterations restrict ki hain.
        for step in range(self.max_steps):

            print(f"\n[AGENT STEP {step + 1}]")

            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=self.config
            )

            # Track token usage
            if response.usage_metadata:
                total_tokens += (
                    response.usage_metadata.total_token_count
                    or 0
                )

            function_calls = response.function_calls

            # Stop if no more tools are required
            if not function_calls:

                elapsed = time.perf_counter() - start_time

                print("\n--- EXECUTION REPORT ---")
                print("Steps:", step + 1)
                print("Total tokens:", total_tokens)
                print(f"Execution time: {elapsed:.2f}s")

                return response.text or "No answer received."

            # Preserve original model response
            # Model ko next iteration mein pata hona chahiye ki usne previous iteration mein kaunsa function request kiya tha.
            # Sirf result bhejna sufficient nahi hai. Original function call context bhi preserve karna hai.
            # Original model content preserve karne se call-related metadata aur model-specific information bhi retain ho sakti hai.
            contents.append(
                response.candidates[0].content
            )

            tool_responses = []

            # Execute requested tools
            for call in function_calls:

                name = call.name
                arguments = dict(call.args or {})

                print("[TOOL SELECTED]", name)
                print("[ARGUMENTS]", arguments)

                result = self.execute_tool(
                    name,
                    arguments
                )

                print("[OBSERVATION]", result)

                part = types.Part.from_function_response(
                    name=name,
                    response=result
                )

                # Preserve function call ID if available
                if call.id:
                    part.function_response.id = call.id

                tool_responses.append(part)

            # Send tool results back to the model
            contents.append(
                types.Content(
                    role="user",
                    parts=tool_responses
                )
            )

        return "Agent stopped: maximum steps reached."
