"use client";

import { useState } from "react";
import { Search, SendHorizonal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";

type Message = { role: "user" | "assistant"; text: string };

export function ChatPanel() {
  const [chatInput, setChatInput] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const text = chatInput.trim();
    if (!text) return;
    setMessages((prev) => [...prev, { role: "user", text }]);
    setChatInput("");
  }

  return (
    <div className="mt-auto flex flex-col gap-3 rounded-2xl border bg-card p-4">
      <div className="flex max-h-64 flex-col gap-3 overflow-y-auto">
        {messages.length === 0 && (
          <p className="text-sm text-muted-foreground">
            Ask the AI about a team to get started.
          </p>
        )}
        {messages.map((m, idx) => (
          <div
            key={idx}
            className={cn(
              "max-w-[80%] rounded-xl px-4 py-2 text-sm",
              m.role === "user"
                ? "self-end bg-primary text-primary-foreground"
                : "self-start bg-secondary text-secondary-foreground"
            )}
          >
            {m.text}
          </div>
        ))}
      </div>
      <form onSubmit={handleSubmit} className="flex items-center gap-2">
        <Search className="h-5 w-5 shrink-0 text-muted-foreground" />
        <Input
          value={chatInput}
          onChange={(e) => setChatInput(e.target.value)}
          placeholder="Ask the AI about a team..."
          className="h-10"
        />
        <Button type="submit" size="icon">
          <SendHorizonal className="h-4 w-4" />
        </Button>
      </form>
    </div>
  );
}
