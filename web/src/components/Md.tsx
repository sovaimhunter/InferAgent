import Markdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";

// 模型写的回答用 Markdown 排版。react-markdown 默认不渲染 HTML 标签，模型输出里夹 <script> 也只会当文字。
// inline：只要加粗、斜体、行内代码这类，不分段（用在一行理由里）。
// 不要标题、图片：回答里用不着。链接只认后端换出来的出处角标（#cite-n笔记号、#cite-p段落号），
// 别的链接只显示文字，免得模型写出外链。

const BLOCK = ["p", "strong", "em", "del", "code", "ul", "ol", "li", "blockquote", "br", "table", "thead", "tbody", "tr", "th", "td", "hr", "a"];
const INLINE = ["strong", "em", "del", "code", "br"];

export type CiteProps = {
  active: string | null; // 当前点开的出处
  hearsay: (key: string) => boolean; // 这条出处是人物说的 / 心想的（不是旁白交代的）
  onCite: (key: string) => void;
};

function components(cite?: CiteProps): Components {
  return {
    a({ href, children }) {
      const key = href?.match(/^#cite-([np][\d-]+)$/)?.[1];
      if (key && cite) {
        const cls = ["mark", cite.hearsay(key) && "hearsay", cite.active === key && "on"];
        return (
          <button
            type="button"
            className={cls.filter(Boolean).join(" ")}
            onClick={() => cite.onCite(key)}
          >
            {children}
          </button>
        );
      }
      return <>{children}</>;
    },
  };
}

export function Md({
  children,
  inline = false,
  className,
  cite,
}: {
  children: string;
  inline?: boolean;
  className?: string;
  cite?: CiteProps;
}) {
  const md = (
    <Markdown
      remarkPlugins={[remarkGfm]}
      allowedElements={inline ? INLINE : BLOCK}
      unwrapDisallowed
      components={components(cite)}
    >
      {children}
    </Markdown>
  );
  return inline ? (
    <span className={className}>{md}</span>
  ) : (
    <div className={`md ${className ?? ""}`}>{md}</div>
  );
}
