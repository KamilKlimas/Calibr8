import './FpsBackground.css'

type Particle = {
  x: number
  y: number
  vx: number
  vy: number
  driftX: number
  driftY: number
  size: number
  phase: number
  warm: boolean
  alt: boolean
}

type Spark = { x: number; y: number; vx: number; vy: number; life: number }

type Tracer = { x: number; y: number; vx: number; vy: number }

const AREA_PER_PARTICLE = 11000
const MAX_PARTICLES = 140
const REPEL_RADIUS = 140
const LINK_RADIUS = 170
const SPARK_LIFE = 40
const TRACER_LENGTH = 140
const COLOR_REFRESH_MS = 500
const INTERACTIVE = 'button, a[href], input, select, textarea, label, summary, [role="button"]'

export function FpsBackground() {
  return <canvas className="fps-background" ref={mountBackground} aria-hidden="true" />
}

function mountBackground(canvas: HTMLCanvasElement | null) {
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')
  const pointer = { x: 0, y: 0, active: false, overControl: false, lock: 0 }
  let particles: Particle[] = []
  let sparks: Spark[] = []
  let tracers: Tracer[] = []
  let width = 0
  let height = 0
  let glow = '#ff6a13'
  let glow2 = glow
  let ink = '#f2eee8'
  let colorsReadAt = -Infinity
  let lastFrame = performance.now()
  let frameId = 0

  function readColors(now: number) {
    const style = getComputedStyle(document.documentElement)
    glow = style.getPropertyValue('--glow').trim() || glow
    glow2 = style.getPropertyValue('--glow-2').trim() || glow
    ink = style.getPropertyValue('--ink').trim() || ink
    colorsReadAt = now
  }

  function spawnParticle(): Particle {
    const driftX = (Math.random() - 0.5) * 0.3
    const driftY = -0.1 - Math.random() * 0.35
    return {
      x: Math.random() * width,
      y: Math.random() * height,
      vx: driftX,
      vy: driftY,
      driftX,
      driftY,
      size: 1 + Math.random() * 1.8,
      phase: Math.random() * Math.PI * 2,
      warm: Math.random() < 0.55,
      alt: Math.random() < 0.5,
    }
  }

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    width = window.innerWidth
    height = window.innerHeight
    canvas!.width = Math.round(width * dpr)
    canvas!.height = Math.round(height * dpr)
    ctx!.setTransform(dpr, 0, 0, dpr, 0, 0)
    const target = Math.min(MAX_PARTICLES, Math.round((width * height) / AREA_PER_PARTICLE))
    particles = particles.slice(0, target)
    while (particles.length < target) particles.push(spawnParticle())
    if (reducedMotion.matches) draw(0, performance.now())
  }

  function step(dt: number) {
    const lockTarget = pointer.active && !pointer.overControl ? 1 : 0
    pointer.lock += (lockTarget - pointer.lock) * Math.min(1, 0.25 * dt)

    for (const p of particles) {
      if (pointer.active) {
        const dx = p.x - pointer.x
        const dy = p.y - pointer.y
        const dist = Math.hypot(dx, dy)
        if (dist > 0.1 && dist < REPEL_RADIUS) {
          const force = (1 - dist / REPEL_RADIUS) * 0.5 * dt
          p.vx += (dx / dist) * force
          p.vy += (dy / dist) * force
        }
      }
      p.vx += (p.driftX - p.vx) * 0.03 * dt
      p.vy += (p.driftY - p.vy) * 0.03 * dt
      p.x += p.vx * dt
      p.y += p.vy * dt
      p.phase += 0.03 * dt
      if (p.y < -10) p.y = height + 10
      if (p.y > height + 10) p.y = -10
      if (p.x < -10) p.x = width + 10
      if (p.x > width + 10) p.x = -10
    }

    for (const s of sparks) {
      s.vx *= 0.94
      s.vy = s.vy * 0.94 + 0.12 * dt
      s.x += s.vx * dt
      s.y += s.vy * dt
      s.life -= dt
    }
    sparks = sparks.filter((s) => s.life > 0)

    if (Math.random() < dt / 260) spawnTracer()
    for (const t of tracers) {
      t.x += t.vx * dt
      t.y += t.vy * dt
    }
    tracers = tracers.filter(
      (t) => t.x > -TRACER_LENGTH * 2 && t.x < width + TRACER_LENGTH * 2,
    )
  }

  function spawnTracer() {
    const fromLeft = Math.random() < 0.5
    const speed = 28 + Math.random() * 18
    const angle = (Math.random() - 0.5) * 0.25
    tracers.push({
      x: fromLeft ? -TRACER_LENGTH : width + TRACER_LENGTH,
      y: height * (0.15 + Math.random() * 0.7),
      vx: Math.cos(angle) * speed * (fromLeft ? 1 : -1),
      vy: Math.sin(angle) * speed,
    })
  }

  function draw(dt: number, now: number) {
    if (now - colorsReadAt > COLOR_REFRESH_MS) readColors(now)
    ctx!.clearRect(0, 0, width, height)

    for (const p of particles) {
      ctx!.globalAlpha = 0.18 + 0.3 * (0.5 + 0.5 * Math.sin(p.phase))
      ctx!.fillStyle = p.warm ? (p.alt ? glow2 : glow) : ink
      ctx!.fillRect(p.x - p.size / 2, p.y - p.size / 2, p.size, p.size)
    }

    if (pointer.lock > 0.01 && dt > 0) drawLock(now)

    ctx!.lineCap = 'round'
    for (const t of tracers) {
      const speed = Math.hypot(t.vx, t.vy)
      const tailX = t.x - (t.vx / speed) * TRACER_LENGTH
      const tailY = t.y - (t.vy / speed) * TRACER_LENGTH
      const gradient = ctx!.createLinearGradient(tailX, tailY, t.x, t.y)
      gradient.addColorStop(0, 'transparent')
      gradient.addColorStop(1, glow)
      ctx!.globalAlpha = 0.35
      ctx!.strokeStyle = gradient
      ctx!.lineWidth = 1.5
      ctx!.beginPath()
      ctx!.moveTo(tailX, tailY)
      ctx!.lineTo(t.x, t.y)
      ctx!.stroke()
    }

    ctx!.lineWidth = 1.5
    ctx!.strokeStyle = glow
    for (const s of sparks) {
      ctx!.globalAlpha = (s.life / SPARK_LIFE) * 0.9
      ctx!.beginPath()
      ctx!.moveTo(s.x, s.y)
      ctx!.lineTo(s.x - s.vx * 2, s.y - s.vy * 2)
      ctx!.stroke()
    }
    ctx!.globalAlpha = 1
  }

  function drawLock(now: number) {
    ctx!.strokeStyle = glow
    ctx!.lineWidth = 1
    for (const p of particles) {
      const dist = Math.hypot(p.x - pointer.x, p.y - pointer.y)
      if (dist >= LINK_RADIUS) continue
      ctx!.globalAlpha = (1 - dist / LINK_RADIUS) * 0.3 * pointer.lock
      ctx!.beginPath()
      ctx!.moveTo(pointer.x, pointer.y)
      ctx!.lineTo(p.x, p.y)
      ctx!.stroke()
    }

    const gap = 9
    const tick = 7
    ctx!.globalAlpha = 0.55 * pointer.lock
    ctx!.beginPath()
    ctx!.moveTo(pointer.x - gap - tick, pointer.y)
    ctx!.lineTo(pointer.x - gap, pointer.y)
    ctx!.moveTo(pointer.x + gap, pointer.y)
    ctx!.lineTo(pointer.x + gap + tick, pointer.y)
    ctx!.moveTo(pointer.x, pointer.y - gap - tick)
    ctx!.lineTo(pointer.x, pointer.y - gap)
    ctx!.moveTo(pointer.x, pointer.y + gap)
    ctx!.lineTo(pointer.x, pointer.y + gap + tick)
    ctx!.stroke()

    const spin = now / 1400
    ctx!.globalAlpha = 0.3 * pointer.lock
    for (let i = 0; i < 4; i++) {
      const start = spin + (i * Math.PI) / 2
      ctx!.beginPath()
      ctx!.arc(pointer.x, pointer.y, 26, start, start + Math.PI / 5)
      ctx!.stroke()
    }
  }

  function frame(now: number) {
    const dt = Math.min((now - lastFrame) / (1000 / 60), 3)
    lastFrame = now
    step(dt)
    draw(dt, now)
    frameId = requestAnimationFrame(frame)
  }

  function start() {
    cancelAnimationFrame(frameId)
    if (reducedMotion.matches) {
      draw(0, performance.now())
      return
    }
    lastFrame = performance.now()
    frameId = requestAnimationFrame(frame)
  }

  function onPointerMove(event: PointerEvent) {
    pointer.x = event.clientX
    pointer.y = event.clientY
    pointer.active = event.pointerType !== 'touch' || event.buttons > 0
    pointer.overControl = event.target instanceof Element && event.target.closest(INTERACTIVE) !== null
  }

  function onPointerDown(event: PointerEvent) {
    onPointerMove(event)
    if (reducedMotion.matches) return
    for (let i = 0; i < 16; i++) {
      const angle = Math.random() * Math.PI * 2
      const speed = 2 + Math.random() * 5
      sparks.push({
        x: event.clientX,
        y: event.clientY,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - 1.5,
        life: SPARK_LIFE * (0.6 + Math.random() * 0.4),
      })
    }
    for (const p of particles) {
      const dx = p.x - event.clientX
      const dy = p.y - event.clientY
      const dist = Math.hypot(dx, dy)
      if (dist > 0.1 && dist < REPEL_RADIUS * 1.6) {
        const kick = (1 - dist / (REPEL_RADIUS * 1.6)) * 6
        p.vx += (dx / dist) * kick
        p.vy += (dy / dist) * kick
      }
    }
  }

  function onPointerEnd(event: PointerEvent) {
    if (event.pointerType === 'touch') pointer.active = false
  }

  function onPointerOut(event: PointerEvent) {
    if (!event.relatedTarget) pointer.active = false
  }

  resize()
  start()
  window.addEventListener('resize', resize)
  window.addEventListener('pointermove', onPointerMove, { passive: true })
  window.addEventListener('pointerdown', onPointerDown, { passive: true })
  window.addEventListener('pointerup', onPointerEnd, { passive: true })
  window.addEventListener('pointercancel', onPointerEnd, { passive: true })
  document.addEventListener('pointerout', onPointerOut, { passive: true })
  reducedMotion.addEventListener('change', start)

  return () => {
    cancelAnimationFrame(frameId)
    window.removeEventListener('resize', resize)
    window.removeEventListener('pointermove', onPointerMove)
    window.removeEventListener('pointerdown', onPointerDown)
    window.removeEventListener('pointerup', onPointerEnd)
    window.removeEventListener('pointercancel', onPointerEnd)
    document.removeEventListener('pointerout', onPointerOut)
    reducedMotion.removeEventListener('change', start)
  }
}
