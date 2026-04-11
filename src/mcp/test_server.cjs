const { Server } = require("@modelcontextprotocol/sdk/server/index.js");
const { StdioServerTransport } = require("@modelcontextprotocol/sdk/server/stdio.js");
const { ListToolsRequestSchema } = require("@modelcontextprotocol/sdk/types.js");

const server = new Server(
    { name: "test-server", version: "1.0.0" },
    { capabilities: { tools: {} } }
);

server.setRequestHandler(ListToolsRequestSchema, async () => ({
    tools: [{ name: "hello", description: "Hello", inputSchema: { type: "object", properties: {} } }]
}));

const transport = new StdioServerTransport();
server.connect(transport);
