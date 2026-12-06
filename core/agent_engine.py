import time
from google.genai import types


class AgentEngine:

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
        self.tool_registry = {
            tool.__name__: tool
            for tool in tools
        }

        # Disable automatic tool execution
        self.config = types.GenerateContentConfig(
            system_instruction=instructions,
            tools=tools,
            automatic_function_calling=
                types.AutomaticFunctionCallingConfig(
                    disable=True
                )
        )

    def execute_tool(self, name, arguments):

        # Check if the tool is registered
        if name not in self.tool_registry:
            return {"error": "Tool not registered"}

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
