#let accent = rgb("#1f5fae")
#let warm = rgb("#c24e12")
#let quiet = rgb("#5f6b73")
#let panel = rgb("#f3f5f8")
#let line-color = rgb("#d5dae1")
#let sans = ("Avenir Next", "Helvetica Neue")

#let document-style(title: "", body) = {
  set document(title: title)
  set page(
    paper: "a4",
    margin: (x: 2cm, top: 1.8cm, bottom: 1.6cm),
    header: text(font: sans, size: 8pt, fill: quiet)[#title #h(1fr) multilayer-perceptron],
    footer: align(center, text(font: sans, size: 8pt, fill: quiet, context counter(page).display("1 / 1", both: true))),
  )
  set text(font: ("Charter", "Libertinus Serif"), size: 10pt)
  set par(justify: true, leading: 0.62em, spacing: 0.95em)
  set list(marker: text(fill: accent, sym.bullet), spacing: 0.7em)
  set enum(spacing: 0.7em)
  set heading(numbering: "1.1")
  show heading: set text(font: sans, fill: accent)
  show heading.where(level: 1): set text(size: 17pt)
  show heading.where(level: 1): set block(below: 0.8em)
  show heading.where(level: 2): set text(size: 11.5pt)
  show heading.where(level: 2): set block(above: 1.2em, below: 0.6em)
  show raw: set text(font: ("Menlo", "DejaVu Sans Mono"), size: 8.6pt)
  show raw.where(block: true): set text(size: 7.5pt)
  show raw.where(block: true): set par(leading: 0.52em)
  show raw.where(block: true): it => block(width: 100%, fill: panel, inset: 8pt, radius: 3pt, stroke: 0.5pt + line-color, it)
  show figure.caption: set text(font: sans, size: 8.2pt, fill: quiet)
  set figure(gap: 0.6em)
  set table(stroke: (x, y) => (bottom: 0.5pt + line-color), inset: (x: 6pt, y: 4.5pt))
  show table: set text(size: 9pt)
  show table: set par(justify: false)
  show table.cell.where(y: 0): set text(font: sans, weight: "bold", size: 8.4pt, fill: accent)
  body
}

#let banner(title, subtitle) = block(width: 100%, fill: accent, inset: (x: 16pt, y: 14pt), radius: 4pt, below: 1.2em, {
  text(font: sans, size: 21pt, weight: "bold", fill: white, title)
  linebreak()
  text(font: sans, size: 10.5pt, fill: white.darken(8%), subtitle)
})

#let snippet(path, start) = {
  let lines = read("../src/" + path).split("\n")
  let first = lines.position(line => line.trim().starts-with(start))
  let indent = lines.at(first).len() - lines.at(first).trim(at: std.start).len()
  let rest = lines.slice(first)
  let last = rest.position(line => line == " " * indent + "}")
  let body = rest.slice(0, last + 1).map(line => line.slice(calc.min(indent, line.len()))).join("\n")

  block(above: 0.9em, below: 0.9em, {
    text(font: sans, size: 7.8pt, fill: quiet)[src/#path:#(first + 1)]
    v(3pt, weak: true)
    raw(body, block: true, lang: "zig")
  })
}

#let labelled(label, color, body) = block(width: 100%, stroke: (left: 2.5pt + color), inset: (left: 10pt, y: 3pt), above: 0.9em, below: 0.9em, {
  text(font: sans, size: 8pt, weight: "bold", fill: color, upper(label))
  v(4pt, weak: true)
  body
})

#let show-it(body) = labelled("Show", accent, body)
#let expect(body) = labelled("Expect", quiet, body)
#let say(body) = labelled("Say", rgb("#00735f"), body)
#let ask(question, answer) = block(width: 100%, stroke: (left: 2.5pt + warm), inset: (left: 10pt, y: 2pt), above: 0.85em, below: 0.85em)[
  #text(font: sans, size: 8.6pt, weight: "bold", fill: warm, question) \ #answer
]

#let screen(name, caption, width: 100%) = figure(image("figures/" + name + ".png", width: width), caption: caption)
