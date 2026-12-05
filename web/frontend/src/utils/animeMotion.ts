import { animate, createTimeline, stagger, svg, text, utils, type TargetsParam } from "animejs";

// Проверка системного режима сниженного движения
export function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export interface StaggerRevealOptions {
  delayStep?: number;
  startDelay?: number;
  duration?: number;
  offsetY?: number;
  offsetX?: number;
  scaleFrom?: number;
  rotateFrom?: number;
  ease?: string;
}

// Заметное поочерёдное появление элементов (карточки, строки, плитки)
export function animateStaggerReveal(
  targets: TargetsParam | null | undefined,
  opts: StaggerRevealOptions = {},
): () => void {
  if (!targets || prefersReducedMotion()) return () => {};
  const {
    delayStep = 45,
    startDelay = 0,
    duration = 460,
    offsetY = 18,
    offsetX = 0,
    scaleFrom = 0.94,
    rotateFrom = 0,
    ease = "outExpo",
  } = opts;

  const anim = animate(targets, {
    opacity: [0, 1],
    translateY: [offsetY, 0],
    ...(offsetX !== 0 ? { translateX: [offsetX, 0] } : {}),
    ...(scaleFrom !== 1 ? { scale: [scaleFrom, 1] } : {}),
    ...(rotateFrom !== 0 ? { rotate: [rotateFrom, 0] } : {}),
    duration,
    delay: stagger(delayStep, { start: startDelay }),
    ease,
  });

  return () => {
    anim.revert();
  };
}

// 3D-появление карточек с лёгким разворотом и пружиной
export function animateFlipGrid(
  targets: TargetsParam | null | undefined,
  delayStep = 40,
): () => void {
  if (!targets || prefersReducedMotion()) return () => {};
  const anim = animate(targets, {
    opacity: [0, 1],
    scale: [0.85, 1],
    translateY: [22, 0],
    rotate: [-3.5, 0],
    duration: 500,
    delay: stagger(delayStep),
    ease: "outBack",
  });
  return () => {
    anim.revert();
  };
}

// Плавное проигрывание числового счётчика до целевого значения
export function animateCounter(
  el: HTMLElement | null | undefined,
  from: number,
  to: number,
  format: (v: number) => string,
  duration = 900,
): () => void {
  if (!el) return () => {};
  if (prefersReducedMotion()) {
    el.textContent = format(to);
    return () => {};
  }
  const state = { val: from };
  const anim = animate(state, {
    val: to,
    duration,
    ease: "outExpo",
    onRender: () => {
      el.textContent = format(state.val);
    },
    onComplete: () => {
      el.textContent = format(to);
    },
  });
  return () => {
    anim.revert();
    el.textContent = format(to);
  };
}

// Плавный вход при переключении вкладок верхнего уровня
export function animateTabEnter(el: HTMLElement | null | undefined): () => void {
  if (!el || prefersReducedMotion()) return () => {};
  const anim = animate(el, {
    opacity: [0, 1],
    translateY: [24, 0],
    scale: [0.975, 1],
    duration: 460,
    ease: "outExpo",
  });
  return () => {
    anim.revert();
  };
}

// Одноразовое вращение иконки/эмблемы на заданный угол (со сбросом прошлых анимаций)
export function animateSpinOnce(
  target: TargetsParam | null | undefined,
  deg = 360,
  duration = 560,
): () => void {
  if (!target || prefersReducedMotion()) return () => {};
  utils.remove(target);
  const anim = animate(target, {
    rotate: `+=${deg}`,
    scale: [0.82, 1.08, 1],
    duration,
    ease: "outBack",
  });
  return () => {
    anim.revert();
  };
}

// Медленное непрерывное вращение орбитального маркера прибора
export function animateContinuousOrbit(
  target: TargetsParam | null | undefined,
  duration = 18000,
): () => void {
  if (!target || prefersReducedMotion()) return () => {};
  const anim = animate(target, {
    rotate: [0, 360],
    duration,
    loop: true,
    ease: "linear",
  });
  return () => {
    anim.revert();
  };
}

// Механическое нажатие клавиши (Аудиостенд и Арена)
export function animateKeyPress(target: TargetsParam | null | undefined): () => void {
  if (!target || prefersReducedMotion()) return () => {};
  utils.remove(target);
  const anim = animate(target, {
    translateY: [0, 7, -1, 0],
    scale: [1, 0.92, 1.03, 1],
    duration: 280,
    ease: "outBack",
  });
  return () => {
    anim.revert();
  };
}

// Осциллограф: прорисовка дуг внимания + всплеск активных узлов
export function animateSvgOscilloscope(svgEl: SVGSVGElement | null | undefined): () => void {
  if (!svgEl || prefersReducedMotion()) return () => {};
  const paths = Array.from(svgEl.querySelectorAll<SVGGeometryElement>("path[data-crypto-arc]"));
  const nodes = Array.from(svgEl.querySelectorAll<SVGGElement>("g[data-crypto-node='active']"));
  const tl = createTimeline();

  if (paths.length > 0) {
    const drawables = svg.createDrawable(paths);
    tl.add(
      drawables,
      {
        draw: ["0 0", "0 1"],
        duration: 640,
        delay: stagger(130),
        ease: "outCubic",
      },
      0,
    );
  }
  if (nodes.length > 0) {
    tl.add(
      nodes,
      {
        scale: [0.78, 1.12, 1],
        opacity: [0.4, 1],
        duration: 420,
        delay: stagger(75),
        ease: "outBack",
      },
      120,
    );
  }
  return () => {
    tl.revert();
  };
}

// Прыгающий запуск столбиков гистограммы / спектра вероятностей снизу вверх
export function animateBarsRise(
  bars: TargetsParam | null | undefined,
  delayStep = 28,
): () => void {
  if (!bars || prefersReducedMotion()) return () => {};
  const anim = animate(bars, {
    scaleY: [0.05, 1],
    opacity: [0.25, 1],
    duration: 460,
    delay: stagger(delayStep),
    ease: "outBack",
  });
  return () => {
    anim.revert();
  };
}

// Выезд боковой панели или экскурсии
export function animatePanelReveal(
  el: HTMLElement | null | undefined,
  fromX = 48,
): () => void {
  if (!el || prefersReducedMotion()) return () => {};
  const anim = animate(el, {
    opacity: [0, 1],
    translateX: [fromX, 0],
    scale: [0.97, 1],
    duration: 380,
    ease: "outExpo",
  });
  return () => {
    anim.revert();
  };
}

// Яркая входная сцена главного экрана со словами заголовка, плоттером и этапами
export function animateHeroEntrance(
  h1El: HTMLElement | null,
  sideColEl: HTMLElement | null,
  canvasEl: HTMLElement | null,
  kpiItems: Element[],
  stageItems: Element[],
): () => void {
  if (prefersReducedMotion()) return () => {};
  const cleanups: Array<() => void> = [];
  const tl = createTimeline({ defaults: { ease: "outExpo" } });

  if (h1El) {
    const splitter = text.splitText(h1El, { words: true });
    cleanups.push(() => splitter.revert());
    if (splitter.words.length > 0) {
      tl.add(
        splitter.words,
        {
          opacity: [0, 1],
          translateY: [28, 0],
          rotate: [-3, 0],
          scale: [0.92, 1],
          duration: 540,
          delay: stagger(45),
        },
        0,
      );
    }
  }
  if (sideColEl) {
    tl.add(sideColEl, { opacity: [0, 1], translateX: [28, 0], duration: 520 }, 120);
  }
  if (canvasEl) {
    tl.add(canvasEl, { opacity: [0, 1], translateY: [28, 0], scale: [0.96, 1], duration: 560 }, 160);
  }
  if (kpiItems.length > 0) {
    tl.add(
      kpiItems,
      {
        opacity: [0, 1],
        translateY: [18, 0],
        scale: [0.88, 1],
        duration: 440,
        delay: stagger(75),
        ease: "outBack",
      },
      260,
    );
  }
  if (stageItems.length > 0) {
    tl.add(
      stageItems,
      {
        opacity: [0, 1],
        translateX: [-32, 0],
        scale: [0.97, 1],
        duration: 460,
        delay: stagger(65),
      },
      340,
    );
  }

  return () => {
    tl.revert();
    cleanups.forEach((fn) => fn());
  };
}

// Быстрый переход между модулями настольного стенда (плоттер / аудиостенд / утечка)
export function animateWorkbenchSwitch(el: HTMLElement | null | undefined): () => void {
  if (!el || prefersReducedMotion()) return () => {};
  const anim = animate(el, {
    opacity: [0, 1],
    translateY: [10, 0],
    duration: 260,
    ease: "outQuart",
  });
  return () => {
    anim.revert();
  };
}
