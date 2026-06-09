import { Bot, Send } from "lucide-react";
import { FormEvent, useState } from "react";
import { AgentResponse, api, ImageAsset, ToolCall } from "../api/client";
import { ResultGrid } from "../components/ResultGrid";

type Message = {
  role: "user" | "agent";
  text: string;
  toolCalls?: ToolCall[];
};

type Props = {
  setNotice: (message: string) => void;
};

export function AgentChat({ setNotice }: Props) {
  const [input, setInput] = useState("找几张适合做旅行封面的蓝色系风景图，按构图好坏排序");
  const [messages, setMessages] = useState<Message[]>([]);
  const [results, setResults] = useState<ImageAsset[]>([]);
  const [loading, setLoading] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!input.trim()) return;
    setLoading(true);
    setNotice("");
    setMessages((items) => [...items, { role: "user", text: input }]);
    try {
      const response: AgentResponse = await api.agentChat(input, 12);
      setMessages((items) => [...items, { role: "agent", text: response.answer, toolCalls: response.tool_calls }]);
      setResults(response.results ?? []);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Agent 调用失败");
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="page-grid">
      <div className="tool-panel">
        <div className="panel-heading">
          <h2>Agent 对话</h2>
          <span>规则式意图解析 + 工具调用</span>
        </div>
        <div className="chat-log">
          {messages.length === 0 && (
            <div className="empty-state small">
              <Bot size={22} />
              输入自然语言任务
            </div>
          )}
          {messages.map((message, index) => (
            <div key={`${message.role}-${index}`} className={`message ${message.role}`}>
              <p>{message.text}</p>
              {message.toolCalls && (
                <div className="tool-calls">
                  {message.toolCalls.map((call, callIndex) => (
                    <code key={`${call.tool}-${callIndex}`}>{call.tool}</code>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
        <form className="agent-form" onSubmit={submit}>
          <textarea value={input} onChange={(event) => setInput(event.target.value)} rows={4} />
          <button className="primary-btn" disabled={loading || !input.trim()}>
            <Send size={17} />
            发送
          </button>
        </form>
      </div>
      <div className="wide-panel">
        <div className="panel-heading">
          <h2>Agent 结果</h2>
          <span>含解释和分数</span>
        </div>
        <ResultGrid results={results} />
      </div>
    </section>
  );
}

