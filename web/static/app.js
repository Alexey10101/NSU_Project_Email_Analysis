const form = document.querySelector('#upload');
const input = document.querySelector('#files');
const dropzone = document.querySelector('#dropzone');
const queue = document.querySelector('#queue');
const fileList = document.querySelector('#file-list');
const clear = document.querySelector('#clear');
const demo = document.querySelector('#demo');
const submit = document.querySelector('#submit');
const progress = document.querySelector('#progress');
const results = document.querySelector('#results');
const reportSummary = document.querySelector('#summary');
const download = document.querySelector('#download');
const search = document.querySelector('#search');
const filter = document.querySelector('#filter');
const languageFilter = document.querySelector('#language');
const resetLayout = document.querySelector('#reset-layout');
const languages = new Intl.DisplayNames(['ru'], {type: 'language'});
let layoutId;
const table = document.querySelector('#table');
const rows = document.querySelector('#rows');
const detail = document.querySelector('#detail');
const pages = document.querySelector('#pages');
const previous = document.querySelector('#previous');
const next = document.querySelector('#next');

const pageSize = 10;
const mib = 1024 ** 2;
const maxFiles = Number(form.dataset.maxFiles);
const maxEmail = Number(form.dataset.maxEmail);
const maxZip = Number(form.dataset.maxZip);
const strongThreshold = 90;
const verdicts = {ai: 'Скорее да', human: 'Скорее нет', unscored: 'Без оценки', error: 'Ошибка'};
const number = new Intl.NumberFormat('ru-RU', {maximumFractionDigits: 1});

let files = [];
let pending = false;
let report;
let page = 0;
let selected;

function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (className) node.className = className;
    return node;
}

function notice(message = '', error = false) {
    progress.textContent = message;
    progress.hidden = !message;
    progress.classList.toggle('error', error);
}

function fileSize(bytes) {
    if (bytes < 1024) return `${bytes} Б`;
    if (bytes < mib) return `${number.format(bytes / 1024)} КиБ`;
    return `${number.format(bytes / mib)} МиБ`;
}

function showQueue() {
    queue.hidden = !files.length;
    demo.disabled = pending || files.length > 0;
    clear.disabled = pending;
    input.disabled = pending;
    submit.disabled = pending || !files.length;
    document.querySelector('#queue-summary').textContent = `Файлов: ${files.length}`;
    fileList.replaceChildren(...files.map((file, index) => {
        const item = element('li');
        const name = element('div', file.name);
        name.append(element('small', fileSize(file.size)));
        const remove = element('button', 'Убрать', 'text-button');
        remove.type = 'button';
        remove.disabled = pending;
        remove.setAttribute('aria-label', `Убрать ${file.name}`);
        remove.addEventListener('click', () => {
            files.splice(index, 1);
            notice();
            showQueue();
            const buttons = fileList.querySelectorAll('button');
            (buttons[index] || buttons[index - 1] || input).focus();
        });
        item.append(name, remove);
        return item;
    }));
}

function addFiles(incoming) {
    if (pending || !incoming.length) return;
    const added = [...incoming];
    if (added.some(file => !/\.(eml|zip)$/i.test(file.name))) {
        notice('Выбери файлы EML или ZIP.', true);
        return;
    }
    const combined = [...files, ...added];
    const isZip = file => /\.zip$/i.test(file.name);
    if (combined.some(isZip) && combined.length !== 1) {
        notice('Загружай ZIP отдельно от других файлов.', true);
        return;
    }
    if (combined.length > maxFiles || combined.reduce((size, file) => size + file.size, 0) > maxZip) {
        notice(`За один раз можно отправить до ${maxFiles} файлов общим размером до ${fileSize(maxZip)}.`, true);
        return;
    }
    const oversized = added.find(file => !isZip(file) && file.size > maxEmail);
    if (oversized) {
        notice(`Письмо «${oversized.name}» превышает ${fileSize(maxEmail)}.`, true);
        return;
    }
    files = combined;
    notice();
    showQueue();
}

demo.addEventListener('click', async () => {
    pending = true;
    showQueue();
    try {
        const names = ['revision.eml', 'meeting.eml', 'schedule.eml', 'freitag.eml'];
        files = await Promise.all(names.map(async name => {
            const response = await fetch('/static/examples/' + name);
            if (!response.ok) throw new Error('Не удалось загрузить примеры.');
            return new File([await response.blob()], name, {type: 'message/rfc822'});
        }));
    } catch (error) {
        notice(error.message, true);
    } finally {
        pending = false;
        showQueue();
    }
    if (files.length) form.requestSubmit();
});

input.addEventListener('change', () => {
    addFiles(input.files);
    input.value = '';
});
clear.addEventListener('click', () => {
    files = [];
    notice();
    showQueue();
    input.focus();
});
dropzone.addEventListener('dragover', event => {
    event.preventDefault();
    if (!pending) dropzone.classList.add('dragging');
});
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragging'));
dropzone.addEventListener('drop', event => {
    event.preventDefault();
    dropzone.classList.remove('dragging');
    addFiles(event.dataTransfer.files);
});

function category(item) {
    if (item.status !== 'ok') return 'error';
    if (!item.overall.verdict) return 'unscored';
    if (item.overall.status === 'experimental_language') return 'review';
    return item.overall.verdict === 'Human-Written' ? 'human' : 'ai';
}

function verdictLabel(item, status) {
    const score = item.overall?.ai_score;
    if (item.overall?.status === 'experimental_language' && item.overall.verdict) return 'Проверить';
    if (Number.isFinite(score)) {
        if (status === 'ai' && score >= strongThreshold) return 'Да';
        if (status === 'human' && score <= 100 - strongThreshold) return 'Нет';
    }
    return verdicts[status];
}

function percent(score, fallback = 'нет оценки') {
    return Number.isFinite(score) ? `${number.format(score)} %` : fallback;
}

function analysisJson(values) {
    return JSON.stringify(values, (key, value) => key === 'body_preview' ? undefined : value, 2);
}

function listSection(title, items) {
    const section = element('section');
    const list = element('ul');
    list.append(...items.map(item => element('li', item)));
    section.append(element('h4', title), list);
    return section;
}

function showDetail(item) {
    detail.hidden = !item;
    if (!item) {
        detail.replaceChildren();
        return;
    }
    const heading = element('header', null, 'detail-head');
    const name = element('div');
    name.append(element('h3', item.text?.subject || item.file));
    if (item.text?.subject) name.append(element('p', item.file, 'file-name'));
    heading.append(name);
    detail.replaceChildren(heading);

    if (item.status !== 'ok') {
        detail.append(element('p', item.error, 'notice error'));
        return;
    }
    const {overall, text, html, images} = item;
    const score = element('div', null, 'detail-assessment');
    const verdict = category(item);
    if (Number.isFinite(overall.ai_score)) score.append(element('strong', percent(overall.ai_score), 'detail-score'));
    score.append(element('span', `ИИ-правки — ${verdictLabel(item, verdict).toLowerCase()}`, `badge ${verdict}`));
    heading.append(score);
    const language = item.language === 'und' ? 'не определён' : languages.of(item.language);
    detail.append(element('p', 'Язык по тексту — ' + language, 'detail-note'));
    if (item.layout_count > 1) {
        const names = item.layout_languages.map(code => languages.of(code)).join(', ');
        detail.append(element('p', 'Общий шаблон у ' + item.layout_count + ' писем' +
            (names ? ' (' + names + ')' : '') + '. Совпадение само по себе не доказывает генерацию.', 'detail-note'));
        if (!layoutId) {
            const similar = element('button', 'Показать письма с этим шаблоном', 'text-button');
            similar.addEventListener('click', () => {
                layoutId = item.layout_id;
                search.value = '';
                languageFilter.value = '';
                filter.value = 'all';
                resetPage();
            });
            detail.append(similar);
        }
    } else if (item.template_count > 1) {
        detail.append(element('p', 'Та же структура HTML у ' + item.template_count +
            ' писем в загрузке. Совпадение само по себе не доказывает генерацию.', 'detail-note'));
    }
    if (overall.status === 'experimental_language') {
        detail.append(element('p', 'Индекс предварительный. Проверьте письмо вручную.', 'detail-note'));
    } else if (overall.status === 'experimental') {
        detail.append(element('p', 'Экспериментальная оценка с учётом изображений.', 'detail-note'));
    } else if (overall.status === 'partial') {
        detail.append(element('p', 'Итог рассчитан по доступным признакам.', 'detail-note'));
    }
    if (Number.isFinite(overall.threshold)) {
        const method = {paragraphs: 'Абзацы', catboost: 'CatBoost', weighted_paragraphs_image: 'Абзацы и изображения',
            weighted_catboost_image: 'CatBoost и изображения', image_only: 'Изображения'};
        const label = method[overall.method] || overall.method;
        detail.append(element('p', label + ' · порог решения ' + percent(overall.threshold * 100), 'detail-note'));
    }
    if (item.language === 'en' && !item.paragraphs && overall.method.includes('catboost')) {
        detail.append(element('p', 'Для этого текста модель абзацев не применялась.', 'detail-note'));
    }
    if (html.html_ai_score != null) {
        detail.append(element('p', 'Оценка HTML экспериментальная. На итог она не влияет.', 'detail-note'));
    }
    const signals = element('dl', null, 'signals');
    const imageSummary = images.counts.total ? `${images.counts.scored} из ${images.counts.total} оценено` : 'нет доступных';
    const blocks = [
        item.paragraphs ? ['По абзацам', percent(item.paragraphs.ai_score)] : ['Стиль текста', percent(text.text_ai_score)],
        ['HTML', percent(html.html_ai_score, html.has_html ? 'нет оценки' : 'нет HTML')],
        ['Изображения', imageSummary],
    ];
    if (item.characters) {
        blocks.push(['Символы', percent(item.characters.ai_score)]);
        detail.append(element('p', 'Символьная модель проходит проверку. Её оценка не влияет на итог.', 'detail-note'));
    }
    if (item.neural) blocks.push(['FastDetector', percent(item.neural.neural_ai_score)]);
    if (item.multilingual) blocks.push(['Многоязычная модель', percent(item.multilingual.ai_score)]);
    if (item.spans) blocks.push(['Фрагменты текста', percent(item.spans.ai_score)]);
    for (const [label, value] of blocks) {
        const signal = element('div');
        signal.append(element('dt', label), element('dd', value));
        signals.append(signal);
    }
    detail.append(signals);
    const preview = item.body_preview;
    detail.append(element('h4', 'Текст письма'));
    if (preview?.text) {
        const body = element('div', null, 'message-body');
        const chars = Array.from(preview.text);
        let cursor = 0;
        for (const zone of item.zones || []) {
            if (zone.zone !== 'paragraph' || zone.ai_index < zone.threshold || zone.start >= chars.length) continue;
            const mark = element('mark', chars.slice(zone.start, zone.end).join(''));
            mark.title = 'Индекс абзаца ' + percent(zone.ai_index * 100);
            body.append(chars.slice(cursor, zone.start).join(''), mark);
            cursor = zone.end;
        }
        body.append(chars.slice(cursor).join(''));
        if (cursor) detail.append(element('p', 'Цветом выделены абзацы с признаками ИИ-правок.', 'detail-note'));
        body.tabIndex = 0;
        body.setAttribute('aria-label', 'Текст письма');
        detail.append(body);
        if (preview.truncated) detail.append(element('p', 'Показано начало длинного письма.', 'detail-note'));
    } else {
        detail.append(element('p', 'В письме нет текста.', 'detail-note'));
    }
    if (overall.reasons.length) detail.append(listSection('Причины оценки', overall.reasons));
    if (item.spans?.regions?.length) {
        detail.append(listSection('Фрагменты с признаками ИИ', item.spans.regions.slice(0, 20).map(region =>
            `${percent(region.ai_index * 100)} · ${region.text}`)));
    }
    if (images.images.length) {
        detail.append(listSection('Изображения в письме', images.images.map(image => {
            const qr = image.qr_codes.length ? ` · найдено QR: ${image.qr_codes.length}` : '';
            const learned = image.learned?.ai_score == null ? '' : ` · нейросеть ${percent(image.learned.ai_score)}`;
            return `${image.filename} · ${percent(image.image_ai_score, image.error || 'нет оценки')}${learned}${qr}`;
        })));
    }
    if (images.external_images_count) {
        detail.append(element('p', `Внешних изображений: ${images.external_images_count}`, 'detail-note'));
    }
    const raw = element('details');
    raw.append(element('summary', 'Полный JSON по письму'));
    raw.addEventListener('toggle', () => {
        if (raw.open && raw.childElementCount === 1) raw.append(element('pre', analysisJson(item)));
    });
    detail.append(raw);
}

function selectRow(item, row) {
    selected = item;
    for (const candidate of rows.children) {
        const active = candidate === row;
        candidate.dataset.selected = active;
        candidate.querySelector('button').setAttribute('aria-current', String(active));
    }
    showDetail(item);
}

function makeRow(item) {
    const row = element('tr');
    const mail = element('td');
    const subject = item.text?.subject;
    const open = element('button', subject || item.file, 'row-title');
    open.type = 'button';
    open.setAttribute('aria-controls', 'detail');
    open.addEventListener('click', () => {
        selectRow(item, row);
        detail.scrollIntoView({block: 'nearest'});
    });
    mail.append(open);
    if (subject) mail.append(element('p', item.file, 'file-name'));
    const status = category(item);
    const verdict = element('td');
    verdict.append(element('span', verdictLabel(item, status), `badge ${status}`));
    row.append(mail, element('td', percent(item.overall?.ai_score, '—')), verdict);
    return row;
}

function showPage() {
    const query = search.value.trim().toLocaleLowerCase('ru-RU');
    resetLayout.hidden = !layoutId;
    const matching = report.results.filter(item => {
        if (layoutId && layoutId !== item.layout_id) return false;
        if (languageFilter.value && item.language !== languageFilter.value) return false;
        const name = `${item.text?.subject || ''} ${item.file}`.toLocaleLowerCase('ru-RU');
        return name.includes(query) && (filter.value === 'all' || category(item) === filter.value);
    });
    const count = Math.ceil(matching.length / pageSize);
    const visible = matching.slice(page * pageSize, (page + 1) * pageSize);
    const rendered = visible.map(makeRow);
    rows.replaceChildren(...rendered);
    table.hidden = !visible.length;
    document.querySelector('#no-matches').hidden = Boolean(visible.length);
    pages.hidden = count < 2;
    previous.disabled = page === 0;
    next.disabled = page + 1 >= count;
    document.querySelector('#page').textContent = `${page + 1} из ${count}`;
    const current = Math.max(0, visible.indexOf(selected));
    selectRow(visible[current], rendered[current]);
}

function resetPage() {
    page = 0;
    showPage();
}

search.addEventListener('input', resetPage);
filter.addEventListener('change', resetPage);
languageFilter.addEventListener('change', resetPage);
resetLayout.addEventListener('click', () => {
    layoutId = null;
    resetPage();
});
previous.addEventListener('click', () => {
    page -= 1;
    showPage();
});
next.addEventListener('click', () => {
    page += 1;
    showPage();
});

form.addEventListener('submit', async event => {
    event.preventDefault();
    if (pending || !files.length) return;
    const data = new FormData();
    for (const file of files) data.append('files', file);
    const url = new URL(form.action);
    url.searchParams.set('include_body', '1');
    pending = true;
    showQueue();
    notice('Идёт анализ. Большой архив может занять несколько минут.');
    try {
        const response = await fetch(url, {method: 'POST', body: data});
        const payload = await response.json();
        if (!payload.results) throw new Error(payload.error || 'Не удалось получить результат.');
        report = payload;
        layoutId = null;
        const codes = new Set(report.results.map(item => item.language).filter(Boolean));
        languageFilter.replaceChildren(new Option('Все языки', ''));
        for (const code of [...codes].sort()) {
            languageFilter.add(new Option(code === 'und' ? 'Не определён' : languages.of(code), code));
        }
        reportSummary.textContent = `Обработано ${report.analyzed} из ${report.total} · ошибок ${report.errors}`;
        reportSummary.hidden = false;
        search.value = '';
        filter.value = 'all';
        resetPage();
        document.querySelector('#empty').hidden = true;
        results.hidden = false;
        download.hidden = false;
        fileList.scrollTop = 0;
        notice();
    } catch (error) {
        notice(error.message, true);
    } finally {
        pending = false;
        showQueue();
    }
});

download.addEventListener('click', () => {
    const file = new Blob([analysisJson(report)], {type: 'application/json'});
    const url = URL.createObjectURL(file);
    const link = element('a');
    link.href = url;
    link.download = 'email-analysis.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
});
