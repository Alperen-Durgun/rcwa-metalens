import { Fragment, type ReactNode } from "react";

// Minimal Markdown for the recipe reports: headings, pipe tables, bullet lists, paragraphs,
// **bold** and `code`. Built as React elements, so nothing from the report is injected as HTML.
function inline(s: string): ReactNode[] {
  const out: ReactNode[] = [];
  const re = /\*\*(.+?)\*\*|`([^`]+)`/g;
  let last = 0; let m: RegExpExecArray | null; let k = 0;
  while ((m = re.exec(s))) {
    if (m.index > last) out.push(s.slice(last, m.index));
    out.push(m[1] !== undefined ? <b key={k++}>{m[1]}</b> : <code key={k++}>{m[2]}</code>);
    last = re.lastIndex;
  }
  if (last < s.length) out.push(s.slice(last));
  return out;
}

export function Markdown({ text }: { text: string }) {
  const lines = text.replace(/\r/g, "").split("\n");
  const blocks: ReactNode[] = [];
  let i = 0; let key = 0;
  while (i < lines.length) {
    const l = lines[i];
    const h = l.match(/^(#{1,4}) (.*)$/);
    if (h) {
      const level = h[1].length; const body = inline(h[2]);
      blocks.push(level === 1 ? <h1 key={key++}>{body}</h1> : level === 2 ? <h2 key={key++}>{body}</h2> : <h3 key={key++}>{body}</h3>);
      i++; continue;
    }
    if (l.startsWith("|")) {
      const rows: string[] = [];
      while (i < lines.length && lines[i].startsWith("|")) rows.push(lines[i++]);
      const cells = (r: string) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const body = rows.filter((r) => !/^\|[\s|:-]+\|$/.test(r));
      blocks.push(
        <table key={key++}><tbody>{body.map((r, n) => (
          <tr key={n}>{cells(r).map((c, j) => (n === 0 ? <th key={j}>{inline(c)}</th> : <td key={j}>{inline(c)}</td>))}</tr>
        ))}</tbody></table>);
      continue;
    }
    if (/^[*-] /.test(l)) {
      const items: string[] = [];
      while (i < lines.length && /^[*-] /.test(lines[i])) items.push(lines[i++].slice(2));
      blocks.push(<ul key={key++}>{items.map((t, n) => <li key={n}>{inline(t)}</li>)}</ul>);
      continue;
    }
    if (!l.trim()) { i++; continue; }
    const para: string[] = [];
    while (i < lines.length && lines[i].trim() && !/^(#|\||[*-] )/.test(lines[i])) para.push(lines[i++]);
    blocks.push(<p key={key++}>{inline(para.join(" "))}</p>);
  }
  return <Fragment>{blocks}</Fragment>;
}
