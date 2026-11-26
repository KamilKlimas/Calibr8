const HYPHENATED = /^([0-9a-f]{8})-([0-9a-f]{4})-([0-9a-f]{4})-([0-9a-f]{4})-([0-9a-f]{12})$/
const COMPACT = /^([0-9a-f]{8})([0-9a-f]{4})([0-9a-f]{4})([0-9a-f]{4})([0-9a-f]{12})$/
const URN_PREFIX = 'urn:uuid:'

export function normalizeMatchId(typed: string): string | null {
  let text = typed.trim()
  if (text.startsWith(URN_PREFIX)) {
    text = text.slice(URN_PREFIX.length)
  } else if (text.startsWith('{') && text.endsWith('}')) {
    text = text.slice(1, -1)
  }
  text = text.toLowerCase()
  const match = HYPHENATED.exec(text) ?? COMPACT.exec(text)
  return match ? match.slice(1).join('-') : null
}
