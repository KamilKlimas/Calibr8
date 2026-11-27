const NAME_LENGTH = { min: 3, max: 16 }
const TAG_LENGTH = { min: 3, max: 5 }

export type RiotId = { name: string; tag: string }

export type RiotIdParse = { ok: true; riotId: RiotId } | { ok: false; message: string }

function characters(text: string) {
  return [...text].length
}

function between(count: number, range: { min: number; max: number }) {
  return count >= range.min && count <= range.max
}

export function parseRiotId(typed: string): RiotIdParse {
  const hash = typed.lastIndexOf('#')
  if (hash === -1) {
    return { ok: false, message: 'Type the Riot ID as name#tag, for example Name#TAG.' }
  }
  const name = typed.slice(0, hash).trim()
  const tag = typed.slice(hash + 1).trim()
  if (!between(characters(name), NAME_LENGTH)) {
    return {
      ok: false,
      message: `The name before the # has ${NAME_LENGTH.min} to ${NAME_LENGTH.max} characters.`,
    }
  }
  if (!between(characters(tag), TAG_LENGTH)) {
    return {
      ok: false,
      message: `The tag after the # has ${TAG_LENGTH.min} to ${TAG_LENGTH.max} characters.`,
    }
  }
  return { ok: true, riotId: { name, tag } }
}

export function sameRiotId(a: RiotId, b: RiotId) {
  return a.name.toLowerCase() === b.name.toLowerCase() && a.tag.toLowerCase() === b.tag.toLowerCase()
}
