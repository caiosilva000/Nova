//! Lightweight multi-language UI strings for `nova-host` (startup splash screen & in-game F1 menu).
//!
//! Supported languages: English (`en`), Portuguese (`pt`), Spanish (`es`), Russian (`ru`),
//! and Simplified Chinese (`zh`). The active language is stored in a single relaxed `AtomicU8`
//! initialised lazily from `NOVA_LANG` (defaulting to English) and can be switched live via `[L]`
//! on the splash screen or the `Language` row in the F1 settings menu.

use std::sync::atomic::{AtomicU8, Ordering};

/// Supported UI languages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Lang {
    En = 0,
    Pt = 1,
    Es = 2,
    Ru = 3,
    Zh = 4,
}

impl Lang {
    pub const ALL: [Lang; 5] = [Lang::En, Lang::Pt, Lang::Es, Lang::Ru, Lang::Zh];

    /// Parses a language code or name (case-insensitive); falls back to [`Lang::En`].
    pub fn parse(s: &str) -> Self {
        let norm = s.trim().to_ascii_lowercase();
        if norm.starts_with("pt") || norm == "portuguese" || norm == "portugues" || s.trim().eq_ignore_ascii_case("português") {
            Self::Pt
        } else if norm.starts_with("es") || norm == "spanish" || norm == "espanol" || s.trim().eq_ignore_ascii_case("español") {
            Self::Es
        } else if norm.starts_with("ru") || norm == "russian" || s.trim() == "Русский" || s.trim() == "русский" {
            Self::Ru
        } else if norm.starts_with("zh") || norm == "chinese" || norm == "cn" || s.trim() == "中文" {
            Self::Zh
        } else {
            Self::En
        }
    }

    /// Lowercase ISO 639-1 code used in `NOVA_LANG` and `nova-settings.txt`.
    pub const fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::Pt => "pt",
            Self::Es => "es",
            Self::Ru => "ru",
            Self::Zh => "zh",
        }
    }

    /// Short uppercase badge code (`EN`, `PT`, `ES`, `RU`, `ZH`).
    pub const fn short_code(self) -> &'static str {
        match self {
            Self::En => "EN",
            Self::Pt => "PT",
            Self::Es => "ES",
            Self::Ru => "RU",
            Self::Zh => "ZH",
        }
    }

    /// Native display name shown in the language selector.
    pub const fn label(self) -> &'static str {
        match self {
            Self::En => "English",
            Self::Pt => "Português",
            Self::Es => "Español",
            Self::Ru => "Русский",
            Self::Zh => "中文",
        }
    }

    /// Returns the next language in the cycle (`En -> Pt -> Es -> Ru -> Zh -> En`).
    pub const fn next(self) -> Self {
        match self {
            Self::En => Self::Pt,
            Self::Pt => Self::Es,
            Self::Es => Self::Ru,
            Self::Ru => Self::Zh,
            Self::Zh => Self::En,
        }
    }

    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Pt,
            2 => Self::Es,
            3 => Self::Ru,
            4 => Self::Zh,
            _ => Self::En,
        }
    }
}

const UNINIT: u8 = 0xFF;
static ACTIVE_LANG: AtomicU8 = AtomicU8::new(UNINIT);

/// Parses a language string into [`Lang`], defaulting to [`Lang::En`].
pub fn parse(s: &str) -> Lang {
    Lang::parse(s)
}

/// Returns the active UI language, lazily reading `NOVA_LANG` on first call.
pub fn current() -> Lang {
    let raw = ACTIVE_LANG.load(Ordering::Relaxed);
    if raw != UNINIT {
        return Lang::from_u8(raw);
    }
    let parsed = std::env::var("NOVA_LANG").map(|v| Lang::parse(&v)).unwrap_or(Lang::En);
    match ACTIVE_LANG.compare_exchange(UNINIT, parsed as u8, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => parsed,
        Err(existing) => Lang::from_u8(existing),
    }
}

/// Sets the active UI language immediately.
pub fn set(lang: Lang) {
    ACTIVE_LANG.store(lang as u8, Ordering::Release);
}

/// Advances the active UI language to the next one in order and returns it.
pub fn cycle_next() -> Lang {
    let next = current().next();
    set(next);
    next
}

// ---------- Startup splash screen strings ----------

pub struct SplashStrings {
    pub header_title: &'static str,
    pub header_subtitle: &'static str,
    pub badge_fullscreen: &'static str,
    pub badge_windowed: &'static str,
    pub saved_next_launch: &'static str,
    pub prompt_heading: &'static str,
    pub stat_registered: &'static str,
    pub stat_pipelines_unit: &'static str,
    pub stat_fast_queue: &'static str,
    pub stat_built: &'static str,
    pub stat_shaders: &'static str,
    pub opt1_title: &'static str,
    pub opt1_desc: &'static str,
    pub opt2_title: &'static str,
    pub opt2_desc: &'static str,
    pub opt3_title: &'static str,
    pub opt3_desc: &'static str,
    pub opt4_title: &'static str,
    pub opt4_desc: &'static str,
    pub prompt_footer: &'static str,
    pub done_all: &'static str,
    pub done_used: &'static str,
    pub done_shaders: &'static str,
    pub building_all: &'static str,
    pub building_used: &'static str,
    pub building_shaders: &'static str,
    pub done_subtitle: &'static str,
    pub building_all_sub: &'static str,
    pub building_used_sub: &'static str,
    pub building_shaders_sub: &'static str,
    pub elapsed_label: &'static str,
    pub eta_label: &'static str,
    pub card_shaders: &'static str,
    pub card_pipelines: &'static str,
    pub card_remaining: &'static str,
    pub footer_starting: &'static str,
    pub footer_building: &'static str,
}

static SPLASH_EN: SplashStrings = SplashStrings {
    header_title: "SHADER & PIPELINE CACHE",
    header_subtitle: "D3D12.X TRANSLATION LAYER  ·  STARTUP CACHE PRE-BUILD",
    badge_fullscreen: "F11  BORDERLESS FULLSCREEN",
    badge_windowed: "F11  WINDOWED MODE",
    saved_next_launch: "Saved for next launch",
    prompt_heading: "Choose how to prepare shaders and pipelines before the menu:",
    stat_registered: "Registered",
    stat_pipelines_unit: "pipelines",
    stat_fast_queue: "Fast queue",
    stat_built: "Built",
    stat_shaders: "Shaders",
    opt1_title: "[1]  FULL PRE-COMPILE  (ALL PIPELINES & SHADERS)",
    opt1_desc: "Compiles every registered pipeline before the menu (periodic saves; press ESC anytime to keep progress).",
    opt2_title: "[2]  FAST PRE-WARM  (USED PIPELINES ONLY)",
    opt2_desc: "Translates shaders and compiles pipelines from previous runs (pipelines.used). Faster start.",
    opt3_title: "[3]  SHADERS ONLY  (CPU TRANSLATION)",
    opt3_desc: "Fast CPU-only shader translation to disk cache. Host pipelines compile in the background while playing.",
    opt4_title: "[4]  SKIP  -  BUILD IN BACKGROUND",
    opt4_desc: "Enter the game immediately while shaders and pipelines compile asynchronously.",
    prompt_footer: "UP/DOWN SELECT  |  ENTER CONFIRM  |  1-4 MODE  |  ESC SKIP  |  L LANG  |  F11 FULLSCREEN",
    done_all: "Full pipeline & shader pre-compile complete!",
    done_used: "Fast pipeline & shader pre-warm complete!",
    done_shaders: "Shader pre-translation complete!",
    building_all: "Full pre-compile: compiling ALL registered pipelines & shaders...",
    building_used: "Fast pre-warm: compiling used pipelines & shaders...",
    building_shaders: "Pre-translating shaders to DXIL cache...",
    done_subtitle: "Cache saved to disk. Entering the game...",
    building_all_sub: "Progress is saved periodically to pipelines.bin. Press ESC anytime to keep progress and play.",
    building_used_sub: "Compiled pipelines are cached on disk so future launches start much faster.",
    building_shaders_sub: "Translating console shaders on CPU threads. Host pipelines will compile in background.",
    elapsed_label: "ELAPSED",
    eta_label: "ETA",
    card_shaders: "SHADERS TRANSLATED",
    card_pipelines: "PIPELINES BUILT",
    card_remaining: "REMAINING",
    footer_starting: "STARTING GAME...",
    footer_building: "ESC SKIP & CONTINUE IN BACKGROUND  |  L LANGUAGE  |  F11 FULLSCREEN",
};

static SPLASH_PT: SplashStrings = SplashStrings {
    header_title: "CACHE DE SHADERS E PIPELINES",
    header_subtitle: "CAMADA D3D12.X  ·  PRÉ-COMPILAÇÃO DE CACHE INICIAL",
    badge_fullscreen: "F11  TELA CHEIA SEM BORDAS",
    badge_windowed: "F11  MODO JANELA",
    saved_next_launch: "Salvo para o próximo início",
    prompt_heading: "Escolha como preparar shaders e pipelines antes do menu:",
    stat_registered: "Registrados",
    stat_pipelines_unit: "pipelines",
    stat_fast_queue: "Fila rápida",
    stat_built: "Compilados",
    stat_shaders: "Shaders",
    opt1_title: "[1]  PRÉ-COMPILAÇÃO COMPLETA  (TODOS OS PIPELINES E SHADERS)",
    opt1_desc: "Compila todos os pipelines registrados antes do menu (salva periodicamente; ESC mantém o progresso).",
    opt2_title: "[2]  PRÉ-AQUECIMENTO RÁPIDO  (APENAS PIPELINES USADOS)",
    opt2_desc: "Traduz shaders e compila pipelines de sessões anteriores (pipelines.used). Início mais rápido.",
    opt3_title: "[3]  APENAS SHADERS  (TRADUÇÃO NA CPU)",
    opt3_desc: "Tradução rápida de shaders na CPU para o cache em disco. Pipelines compilam em segundo plano.",
    opt4_title: "[4]  PULAR  -  COMPILAR EM SEGUNDO PLANO",
    opt4_desc: "Entre no jogo imediatamente enquanto shaders e pipelines compilam de forma assíncrona.",
    prompt_footer: "CIMA/BAIXO SELECIONAR  |  ENTER CONFIRMAR  |  1-4 MODO  |  ESC PULAR  |  L IDIOMA  |  F11 TELA CHEIA",
    done_all: "Pré-compilação completa de pipelines e shaders concluída!",
    done_used: "Pré-aquecimento rápido de pipelines e shaders concluído!",
    done_shaders: "Pré-tradução de shaders concluída!",
    building_all: "Pré-compilação completa: compilando TODOS os pipelines e shaders...",
    building_used: "Pré-aquecimento rápido: compilando pipelines e shaders usados...",
    building_shaders: "Pré-traduzindo shaders para o cache DXIL...",
    done_subtitle: "Cache salvo em disco. Entrando no jogo...",
    building_all_sub: "O progresso é salvo periodicamente em pipelines.bin. Pressione ESC para manter e jogar.",
    building_used_sub: "Pipelines compilados ficam em disco para inicializações futuras muito mais rápidas.",
    building_shaders_sub: "Traduzindo shaders em threads de CPU. Os pipelines serão compilados em segundo plano.",
    elapsed_label: "DECORRIDO",
    eta_label: "RESTANTE",
    card_shaders: "SHADERS TRADUZIDOS",
    card_pipelines: "PIPELINES COMPILADOS",
    card_remaining: "RESTANTES",
    footer_starting: "INICIANDO O JOGO...",
    footer_building: "ESC PULAR E CONTINUAR EM SEGUNDO PLANO  |  L IDIOMA  |  F11 TELA CHEIA",
};

static SPLASH_ES: SplashStrings = SplashStrings {
    header_title: "CACHÉ DE SHADERS Y PIPELINES",
    header_subtitle: "CAPA D3D12.X  ·  PRECOMPILACIÓN DE CACHÉ INICIAL",
    badge_fullscreen: "F11  PANTALLA COMPLETA",
    badge_windowed: "F11  MODO VENTANA",
    saved_next_launch: "Guardado para el próximo inicio",
    prompt_heading: "Elige cómo preparar shaders y pipelines antes del menú:",
    stat_registered: "Registrados",
    stat_pipelines_unit: "pipelines",
    stat_fast_queue: "Cola rápida",
    stat_built: "Compilados",
    stat_shaders: "Shaders",
    opt1_title: "[1]  PRECOMPILACIÓN COMPLETA  (TODOS LOS PIPELINES Y SHADERS)",
    opt1_desc: "Compila cada pipeline registrado antes del menú (guardado periódico; pulsa ESC para conservar progreso).",
    opt2_title: "[2]  PRECALENTAMIENTO RÁPIDO  (SOLO PIPELINES USADOS)",
    opt2_desc: "Traduce shaders y compila pipelines de sesiones anteriores (pipelines.used). Inicio más rápido.",
    opt3_title: "[3]  SOLO SHADERS  (TRADUCCIÓN EN CPU)",
    opt3_desc: "Traducción rápida de shaders en CPU al caché en disco. Los pipelines se compilan en segundo plano.",
    opt4_title: "[4]  OMITIR  -  COMPILAR EN SEGUNDO PLANO",
    opt4_desc: "Entra al juego de inmediato mientras los shaders y pipelines se compilan de forma asíncrona.",
    prompt_footer: "ARRIBA/ABAJO ELEGIR  |  ENTER CONFIRMAR  |  1-4 MODO  |  ESC OMITIR  |  L IDIOMA  |  F11 PANTALLA",
    done_all: "¡Precompilación completa de pipelines y shaders finalizada!",
    done_used: "¡Precalentamiento rápido de pipelines y shaders finalizado!",
    done_shaders: "¡Pretraducción de shaders finalizada!",
    building_all: "Precompilación completa: compilando TODOS los pipelines y shaders...",
    building_used: "Precalentamiento rápido: compilando pipelines y shaders usados...",
    building_shaders: "Pretraduciendo shaders al caché DXIL...",
    done_subtitle: "Caché guardado en disco. Entrando al juego...",
    building_all_sub: "El progreso se guarda periódicamente en pipelines.bin. Pulsa ESC para guardarlo y jugar.",
    building_used_sub: "Los pipelines compilados se guardan en disco para iniciar mucho más rápido después.",
    building_shaders_sub: "Traduciendo shaders en hilos de CPU. Los pipelines se compilarán en segundo plano.",
    elapsed_label: "TRANSC.",
    eta_label: "ESTIMADO",
    card_shaders: "SHADERS TRADUCIDOS",
    card_pipelines: "PIPELINES COMPILADOS",
    card_remaining: "RESTANTES",
    footer_starting: "INICIANDO EL JUEGO...",
    footer_building: "ESC OMITIR Y SEGUIR EN SEGUNDO PLANO  |  L IDIOMA  |  F11 PANTALLA COMPLETA",
};

static SPLASH_RU: SplashStrings = SplashStrings {
    header_title: "КЭШ ШЕЙДЕРОВ И КОНВЕЙЕРОВ",
    header_subtitle: "СЛОЙ ТРАНСЛЯЦИИ D3D12.X  ·  ПРЕДКОМПИЛЯЦИЯ КЭША",
    badge_fullscreen: "F11  ПОЛНЫЙ ЭКРАН",
    badge_windowed: "F11  ОКОННЫЙ РЕЖИМ",
    saved_next_launch: "Сохранено для след. запуска",
    prompt_heading: "Выберите способ подготовки шейдеров и конвейеров до меню:",
    stat_registered: "Всего",
    stat_pipelines_unit: "конвейеров",
    stat_fast_queue: "Быстрая очередь",
    stat_built: "Собрано",
    stat_shaders: "Шейдеры",
    opt1_title: "[1]  ПОЛНАЯ ПРЕДКОМПИЛЯЦИЯ  (ВСЕ КОНВЕЙЕРЫ И ШЕЙДЕРЫ)",
    opt1_desc: "Компилирует все конвейеры до меню (периодическое сохранение; нажмите ESC в любой момент).",
    opt2_title: "[2]  БЫСТРЫЙ ПРОГРЕВ  (ТОЛЬКО ИСПОЛЬЗУЕМЫЕ)",
    opt2_desc: "Транслирует шейдеры и компилирует конвейеры из прошлых запусков (pipelines.used). Быстрый старт.",
    opt3_title: "[3]  ТОЛЬКО ШЕЙДЕРЫ  (ТРАНСЛЯЦИЯ НА ЦП)",
    opt3_desc: "Быстрая трансляция шейдеров на ЦП в кэш на диске. Конвейеры соберутся в фоне во время игры.",
    opt4_title: "[4]  ПРОПУСТИТЬ  -  СБОРКА В ФОНЕ",
    opt4_desc: "Войти в игру сразу, пока шейдеры и конвейеры компилируются в фоновом режиме.",
    prompt_footer: "ВВЕРХ/ВНИЗ ВЫБОР  |  ENTER ОК  |  1-4 РЕЖИМ  |  ESC ПРОПУСК  |  L ЯЗЫК  |  F11 ЭКРАН",
    done_all: "Полная предкомпиляция конвейеров и шейдеров завершена!",
    done_used: "Быстрый прогрев конвейеров и шейдеров завершён!",
    done_shaders: "Предтрансляция шейдеров завершена!",
    building_all: "Полная предкомпиляция: сборка ВСЕХ конвейеров и шейдеров...",
    building_used: "Быстрый прогрев: сборка используемых конвейеров и шейдеров...",
    building_shaders: "Предтрансляция шейдеров в кэш DXIL...",
    done_subtitle: "Кэш сохранён на диск. Вход в игру...",
    building_all_sub: "Прогресс периодически сохраняется в pipelines.bin. Нажмите ESC, чтобы сохранить и играть.",
    building_used_sub: "Собранные конвейеры кэшируются на диск для ускорения следующих запусков.",
    building_shaders_sub: "Трансляция шейдеров на потоках ЦП. Конвейеры соберутся в фоновом режиме.",
    elapsed_label: "ПРОШЛО",
    eta_label: "ОСТАЛОСЬ",
    card_shaders: "ШЕЙДЕРОВ ПЕРЕВЕДЕНО",
    card_pipelines: "КОНВЕЙЕРОВ СОБРАНО",
    card_remaining: "ОСТАЛОСЬ",
    footer_starting: "ЗАПУСК ИГРЫ...",
    footer_building: "ESC ПРОПУСТИТЬ И ПРОДОЛЖИТЬ В ФОНЕ  |  L ЯЗЫК  |  F11 ПОЛНЫЙ ЭКРАН",
};

static SPLASH_ZH: SplashStrings = SplashStrings {
    header_title: "着色器与管线缓存",
    header_subtitle: "D3D12.X 转换层  ·  启动缓存预编译",
    badge_fullscreen: "F11  无边框全屏",
    badge_windowed: "F11  窗口模式",
    saved_next_launch: "已保存，下次启动生效",
    prompt_heading: "请选择进入菜单前的着色器与管线准备方式：",
    stat_registered: "已注册",
    stat_pipelines_unit: "个管线",
    stat_fast_queue: "快速队列",
    stat_built: "已构建",
    stat_shaders: "着色器",
    opt1_title: "[1]  完整预编译  （全部管线与着色器）",
    opt1_desc: "在进入菜单前编译所有已注册管线（定期自动保存；可随时按 ESC 保留进度并进入游戏）。",
    opt2_title: "[2]  快速预热  （仅常用管线）",
    opt2_desc: "仅翻译着色器并编译历史运行使用过的管线（pipelines.used），启动更快。",
    opt3_title: "[3]  仅编译着色器  （CPU 转换）",
    opt3_desc: "仅在 CPU 上快速将着色器转换至磁盘缓存，主机管线将在游玩时于后台编译。",
    opt4_title: "[4]  跳过  -  后台编译",
    opt4_desc: "立即进入游戏，着色器与管线将在后台异步编译。",
    prompt_footer: "上/下 选择  |  ENTER 确认  |  1-4 模式  |  ESC 跳过  |  L 语言  |  F11 全屏",
    done_all: "完整管线与着色器预编译完成！",
    done_used: "快速管线与着色器预热完成！",
    done_shaders: "着色器预转换完成！",
    building_all: "完整预编译：正在编译全部已注册管线与着色器...",
    building_used: "快速预热：正在编译常用管线与着色器...",
    building_shaders: "正在将着色器预转换至 DXIL 缓存...",
    done_subtitle: "缓存已保存至磁盘，正在进入游戏...",
    building_all_sub: "进度会定期保存至 pipelines.bin。可随时按 ESC 保留进度并开始游戏。",
    building_used_sub: "已编译的管线会缓存到磁盘，下次启动将显著提速。",
    building_shaders_sub: "正在使用 CPU 线程转换着色器，主机管线将在后台编译。",
    elapsed_label: "已用时间",
    eta_label: "预计剩余",
    card_shaders: "已转换着色器",
    card_pipelines: "已构建管线",
    card_remaining: "剩余任务",
    footer_starting: "正在启动游戏...",
    footer_building: "ESC 跳过并转入后台编译  |  L 切换语言  |  F11 全屏",
};

/// Returns the static translation table for the startup splash screen.
pub fn splash(lang: Lang) -> &'static SplashStrings {
    match lang {
        Lang::En => &SPLASH_EN,
        Lang::Pt => &SPLASH_PT,
        Lang::Es => &SPLASH_ES,
        Lang::Ru => &SPLASH_RU,
        Lang::Zh => &SPLASH_ZH,
    }
}

// ---------- In-game F1 settings menu strings ----------

pub struct OsdStrings {
    pub title: &'static str,
    pub close_hint: &'static str,
    pub action_save: &'static str,
    pub action_reset: &'static str,
    pub status_live_tag: &'static str,
    pub status_restart_tag: &'static str,
    pub status_saved: &'static str,
    pub status_reset: &'static str,
    pub status_save_err: &'static str,
    pub footer: &'static str,
}

static OSD_EN: OsdStrings = OsdStrings {
    title: "NOVA SETTINGS",
    close_hint: "F1 CLOSE",
    action_save: "SAVE SETTINGS",
    action_reset: "RESET DEFAULTS",
    status_live_tag: "LIVE",
    status_restart_tag: "SAVED, RESTART",
    status_saved: "SAVED TO NOVA-SETTINGS.TXT",
    status_reset: "RESET TO DEFAULTS",
    status_save_err: "SAVE ERR",
    footer: "UP/DN MOVE  ·  LT/RT SET  ·  ENTER CONFIRM  ·  ESC CLOSE",
};

static OSD_PT: OsdStrings = OsdStrings {
    title: "CONFIGURAÇÕES NOVA",
    close_hint: "F1 FECHAR",
    action_save: "SALVAR CONFIGURAÇÕES",
    action_reset: "RESTAURAR PADRÕES",
    status_live_tag: "AO VIVO",
    status_restart_tag: "SALVO, REINICIE",
    status_saved: "SALVO EM NOVA-SETTINGS.TXT",
    status_reset: "PADRÕES RESTAURADOS",
    status_save_err: "ERRO AO SALVAR",
    footer: "CIMA/BAIXO MOVER  ·  ESQ/DIR ALTERAR  ·  ENTER OK  ·  ESC FECHAR",
};

static OSD_ES: OsdStrings = OsdStrings {
    title: "AJUSTES DE NOVA",
    close_hint: "F1 CERRAR",
    action_save: "GUARDAR AJUSTES",
    action_reset: "RESTABLECER",
    status_live_tag: "EN VIVO",
    status_restart_tag: "GUARDADO, REINICIA",
    status_saved: "GUARDADO EN NOVA-SETTINGS.TXT",
    status_reset: "AJUSTES RESTABLECIDOS",
    status_save_err: "ERROR AL GUARDAR",
    footer: "ARR/ABJ MOVER  ·  IZQ/DER CAMBIAR  ·  ENTER OK  ·  ESC CERRAR",
};

static OSD_RU: OsdStrings = OsdStrings {
    title: "НАСТРОЙКИ NOVA",
    close_hint: "F1 ЗАКРЫТЬ",
    action_save: "СОХРАНИТЬ НАСТРОЙКИ",
    action_reset: "СБРОСИТЬ ПО УМОЛЧ.",
    status_live_tag: "СРАЗУ",
    status_restart_tag: "СОХРАНЕНО, ПЕРЕЗАПУСК",
    status_saved: "СОХРАНЕНО В NOVA-SETTINGS.TXT",
    status_reset: "СБРОШЕНО ПО УМОЛЧАНИЮ",
    status_save_err: "ОШИБКА СОХРАНЕНИЯ",
    footer: "ВВЕРХ/ВНИЗ ВЫБОР  ·  ВЛЕВО/ВПРАВО ЗНАЧ.  ·  ENTER ОК  ·  ESC ЗАКРЫТЬ",
};

static OSD_ZH: OsdStrings = OsdStrings {
    title: "NOVA 设置",
    close_hint: "F1 关闭",
    action_save: "保存设置",
    action_reset: "恢复默认设置",
    status_live_tag: "立即生效",
    status_restart_tag: "已保存，需重启",
    status_saved: "已保存至 NOVA-SETTINGS.TXT",
    status_reset: "已恢复默认设置",
    status_save_err: "保存失败",
    footer: "上/下 移动  ·  左/右 调整  ·  ENTER 确认  ·  ESC 关闭",
};

/// Returns the static translation table for the in-game F1 settings menu.
pub fn osd(lang: Lang) -> &'static OsdStrings {
    match lang {
        Lang::En => &OSD_EN,
        Lang::Pt => &OSD_PT,
        Lang::Es => &OSD_ES,
        Lang::Ru => &OSD_RU,
        Lang::Zh => &OSD_ZH,
    }
}

/// Returns the localised display label for a known `SETTINGS` key in the F1 menu.
pub fn setting_label(lang: Lang, key: &str, fallback: &'static str) -> &'static str {
    match (lang, key) {
        (Lang::En, "NOVA_VSYNC") => "VSYNC",
        (Lang::Pt, "NOVA_VSYNC") => "VSYNC",
        (Lang::Es, "NOVA_VSYNC") => "VSYNC",
        (Lang::Ru, "NOVA_VSYNC") => "ВЕРТ. СИНХРОНИЗАЦИЯ",
        (Lang::Zh, "NOVA_VSYNC") => "垂直同步",

        (Lang::En, "NOVA_AMBIENT") => "AMBIENT GI",
        (Lang::Pt, "NOVA_AMBIENT") => "GI AMBIENTE",
        (Lang::Es, "NOVA_AMBIENT") => "GI AMBIENTAL",
        (Lang::Ru, "NOVA_AMBIENT") => "ФОНОВОЕ GI",
        (Lang::Zh, "NOVA_AMBIENT") => "环境全局光照",

        (Lang::En, "NOVA_AMBIENT_SPECULAR") => "SPECULAR GI",
        (Lang::Pt, "NOVA_AMBIENT_SPECULAR") => "GI ESPECULAR",
        (Lang::Es, "NOVA_AMBIENT_SPECULAR") => "GI ESPECULAR",
        (Lang::Ru, "NOVA_AMBIENT_SPECULAR") => "ОТРАЖЕНИЯ GI",
        (Lang::Zh, "NOVA_AMBIENT_SPECULAR") => "镜面全局光照",

        (Lang::En, "NOVA_DETILE_BUDGET_MB") => "DETILE BUDGET",
        (Lang::Pt, "NOVA_DETILE_BUDGET_MB") => "ORÇAMENTO DETILE",
        (Lang::Es, "NOVA_DETILE_BUDGET_MB") => "LÍMITE DETILE",
        (Lang::Ru, "NOVA_DETILE_BUDGET_MB") => "ЛИМИТ DETILE",
        (Lang::Zh, "NOVA_DETILE_BUDGET_MB") => "解瓦片预算",

        (Lang::En, "NOVA_MIRRORS_L0") => "MIRRORS L0",
        (Lang::Pt, "NOVA_MIRRORS_L0") => "ESPELHOS L0",
        (Lang::Es, "NOVA_MIRRORS_L0") => "ESPEJOS L0",
        (Lang::Ru, "NOVA_MIRRORS_L0") => "ЗЕРКАЛА L0",
        (Lang::Zh, "NOVA_MIRRORS_L0") => "镜像 L0",

        (Lang::En, "NOVA_VRAM_EVICT") => "VRAM EVICT",
        (Lang::Pt, "NOVA_VRAM_EVICT") => "DESPEJO DE VRAM",
        (Lang::Es, "NOVA_VRAM_EVICT") => "LIBERAR VRAM",
        (Lang::Ru, "NOVA_VRAM_EVICT") => "ОЧИСТКА VRAM",
        (Lang::Zh, "NOVA_VRAM_EVICT") => "显存回收",

        (Lang::En, "NOVA_RT_SKIP_DEAD") => "RT SKIP DEAD",
        (Lang::Pt, "NOVA_RT_SKIP_DEAD") => "PULAR RT INATIVO",
        (Lang::Es, "NOVA_RT_SKIP_DEAD") => "OMITIR RT INACTIVO",
        (Lang::Ru, "NOVA_RT_SKIP_DEAD") => "ПРОПУСК ПУСТОГО RT",
        (Lang::Zh, "NOVA_RT_SKIP_DEAD") => "跳过无效光追",

        (Lang::En, "NVRT_CONTROLS") => "CONTROLS",
        (Lang::Pt, "NVRT_CONTROLS") => "CONTROLES",
        (Lang::Es, "NVRT_CONTROLS") => "CONTROLES",
        (Lang::Ru, "NVRT_CONTROLS") => "УПРАВЛЕНИЕ",
        (Lang::Zh, "NVRT_CONTROLS") => "控制方式",

        (Lang::En, "NVRT_NATIVE_MOUSE") => "NATIVE MOUSE",
        (Lang::Pt, "NVRT_NATIVE_MOUSE") => "MOUSE NATIVO",
        (Lang::Es, "NVRT_NATIVE_MOUSE") => "RATÓN NATIVO",
        (Lang::Ru, "NVRT_NATIVE_MOUSE") => "НАТИВНАЯ МЫШЬ",
        (Lang::Zh, "NVRT_NATIVE_MOUSE") => "原生鼠标",

        (Lang::En, "NOVA_LANG") => "LANGUAGE",
        (Lang::Pt, "NOVA_LANG") => "IDIOMA",
        (Lang::Es, "NOVA_LANG") => "IDIOMA",
        (Lang::Ru, "NOVA_LANG") => "ЯЗЫК",
        (Lang::Zh, "NOVA_LANG") => "语言",

        _ => fallback,
    }
}

/// Returns a localised display label for a setting value in the F1 menu.
pub fn value_label(lang: Lang, key: &str, value: &str, fallback: &str) -> String {
    if key == "NOVA_LANG" {
        return Lang::parse(value).label().to_owned();
    }
    let translated = match (lang, fallback) {
        (Lang::Pt, "ON") => Some("LIGADO"),
        (Lang::Pt, "OFF") => Some("DESLIGADO"),
        (Lang::Pt, "AUTO") => Some("AUTO"),
        (Lang::Pt, "LOW") => Some("BAIXO"),
        (Lang::Pt, "HIGH") => Some("ALTO"),
        (Lang::Pt, "0.8 (DEF)") => Some("0.8 (PAD)"),
        (Lang::Pt, "ON (DEF)") => Some("LIGADO (PAD)"),
        (Lang::Pt, "KEYBOARD") => Some("TECLADO"),
        (Lang::Pt, "GAMEPAD") => Some("CONTROLE"),

        (Lang::Es, "ON") => Some("SÍ"),
        (Lang::Es, "OFF") => Some("NO"),
        (Lang::Es, "AUTO") => Some("AUTO"),
        (Lang::Es, "LOW") => Some("BAJO"),
        (Lang::Es, "HIGH") => Some("ALTO"),
        (Lang::Es, "0.8 (DEF)") => Some("0.8 (DEF)"),
        (Lang::Es, "ON (DEF)") => Some("SÍ (DEF)"),
        (Lang::Es, "KEYBOARD") => Some("TECLADO"),
        (Lang::Es, "GAMEPAD") => Some("MANDO"),

        (Lang::Ru, "ON") => Some("ВКЛ"),
        (Lang::Ru, "OFF") => Some("ВЫКЛ"),
        (Lang::Ru, "AUTO") => Some("АВТО"),
        (Lang::Ru, "LOW") => Some("НИЗК."),
        (Lang::Ru, "HIGH") => Some("ВЫСОК."),
        (Lang::Ru, "0.8 (DEF)") => Some("0.8 (УМОЛЧ.)"),
        (Lang::Ru, "ON (DEF)") => Some("ВКЛ (УМОЛЧ.)"),
        (Lang::Ru, "KEYBOARD") => Some("КЛАВИАТУРА"),
        (Lang::Ru, "GAMEPAD") => Some("ГЕЙМПАД"),

        (Lang::Zh, "ON") => Some("开启"),
        (Lang::Zh, "OFF") => Some("关闭"),
        (Lang::Zh, "AUTO") => Some("自动"),
        (Lang::Zh, "LOW") => Some("低"),
        (Lang::Zh, "HIGH") => Some("高"),
        (Lang::Zh, "0.8 (DEF)") => Some("0.8（默认）"),
        (Lang::Zh, "ON (DEF)") => Some("开启（默认）"),
        (Lang::Zh, "KEYBOARD") => Some("键盘"),
        (Lang::Zh, "GAMEPAD") => Some("手柄"),

        _ => None,
    };
    translated.unwrap_or(fallback).to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_supported_languages_and_defaults_to_english() {
        assert_eq!(parse("en"), Lang::En);
        assert_eq!(parse("EN"), Lang::En);
        assert_eq!(parse("pt"), Lang::Pt);
        assert_eq!(parse("pt-BR"), Lang::Pt);
        assert_eq!(parse("es"), Lang::Es);
        assert_eq!(parse("ES-419"), Lang::Es);
        assert_eq!(parse("ru"), Lang::Ru);
        assert_eq!(parse("RU"), Lang::Ru);
        assert_eq!(parse("zh"), Lang::Zh);
        assert_eq!(parse("zh-CN"), Lang::Zh);
        assert_eq!(parse("unknown"), Lang::En);
        assert_eq!(parse(""), Lang::En);
    }

    #[test]
    fn cycles_through_all_five_languages() {
        set(Lang::En);
        assert_eq!(current(), Lang::En);
        assert_eq!(cycle_next(), Lang::Pt);
        assert_eq!(cycle_next(), Lang::Es);
        assert_eq!(cycle_next(), Lang::Ru);
        assert_eq!(cycle_next(), Lang::Zh);
        assert_eq!(cycle_next(), Lang::En);
    }

    #[test]
    fn all_languages_return_non_empty_strings() {
        let keys = [
            "NOVA_VSYNC",
            "NOVA_AMBIENT",
            "NOVA_AMBIENT_SPECULAR",
            "NOVA_DETILE_BUDGET_MB",
            "NOVA_MIRRORS_L0",
            "NOVA_VRAM_EVICT",
            "NOVA_RT_SKIP_DEAD",
            "NVRT_CONTROLS",
            "NVRT_NATIVE_MOUSE",
            "NOVA_LANG",
        ];
        for lang in Lang::ALL {
            assert!(!lang.code().is_empty());
            assert!(!lang.short_code().is_empty());
            assert!(!lang.label().is_empty());

            let s = splash(lang);
            for text in [
                s.header_title,
                s.header_subtitle,
                s.badge_fullscreen,
                s.badge_windowed,
                s.saved_next_launch,
                s.prompt_heading,
                s.stat_registered,
                s.stat_pipelines_unit,
                s.stat_fast_queue,
                s.stat_built,
                s.stat_shaders,
                s.opt1_title,
                s.opt1_desc,
                s.opt2_title,
                s.opt2_desc,
                s.opt3_title,
                s.opt3_desc,
                s.opt4_title,
                s.opt4_desc,
                s.prompt_footer,
                s.done_all,
                s.done_used,
                s.done_shaders,
                s.building_all,
                s.building_used,
                s.building_shaders,
                s.done_subtitle,
                s.building_all_sub,
                s.building_used_sub,
                s.building_shaders_sub,
                s.elapsed_label,
                s.eta_label,
                s.card_shaders,
                s.card_pipelines,
                s.card_remaining,
                s.footer_starting,
                s.footer_building,
            ] {
                assert!(!text.is_empty(), "empty splash string for {lang:?}");
            }

            let o = osd(lang);
            for text in [
                o.title,
                o.close_hint,
                o.action_save,
                o.action_reset,
                o.status_live_tag,
                o.status_restart_tag,
                o.status_saved,
                o.status_reset,
                o.status_save_err,
                o.footer,
            ] {
                assert!(!text.is_empty(), "empty osd string for {lang:?}");
            }

            for key in keys {
                assert!(!setting_label(lang, key, "FALLBACK").is_empty());
            }
            assert!(!value_label(lang, "NOVA_LANG", lang.code(), "English").is_empty());
        }
    }
}
