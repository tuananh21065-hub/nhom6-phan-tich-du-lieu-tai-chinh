SET 'pipeline.name' = 'Equara __MODE__';
SET 'parallelism.default' = '1';
SET 'table.local-time-zone' = 'UTC';
SET 'execution.checkpointing.interval' = '10 s';

CREATE TEMPORARY TABLE market_input (
    symbol STRING,
    asset_type STRING,
    bar_at STRING,
    collected_at STRING,
    `open` DOUBLE,
    high DOUBLE,
    low DOUBLE,
    `close` DOUBLE,
    volume DOUBLE,
    `source` STRING,
    market_open BOOLEAN
) WITH (
    'connector' = 'kafka',
    'topic' = '__MODE__.market.raw',
    'properties.bootstrap.servers' = 'redpanda:9092',
    'properties.group.id' = 'equara-flink-__MODE__-market',
    'properties.auto.offset.reset' = 'earliest',
    'scan.startup.mode' = 'group-offsets',
    'format' = 'json',
    'json.ignore-parse-errors' = 'true'
);

CREATE TEMPORARY TABLE market_output WITH (
    'connector' = 'kafka',
    'topic' = '__MODE__.market.processed',
    'properties.bootstrap.servers' = 'redpanda:9092',
    'format' = 'json',
    'sink.delivery-guarantee' = 'at-least-once'
) LIKE market_input (EXCLUDING OPTIONS);

CREATE TEMPORARY TABLE news_input (
    article_id STRING,
    `scope` STRING,
    scope_key STRING,
    title STRING,
    url STRING,
    publisher STRING,
    published_at STRING,
    collected_at STRING,
    positive DOUBLE,
    negative DOUBLE,
    neutral DOUBLE,
    model STRING
) WITH (
    'connector' = 'kafka',
    'topic' = '__MODE__.news.scored',
    'properties.bootstrap.servers' = 'redpanda:9092',
    'properties.group.id' = 'equara-flink-__MODE__-news',
    'properties.auto.offset.reset' = 'earliest',
    'scan.startup.mode' = 'group-offsets',
    'format' = 'json',
    'json.ignore-parse-errors' = 'true'
);

CREATE TEMPORARY TABLE news_output (
    sentiment_score DOUBLE,
    label STRING
) WITH (
    'connector' = 'kafka',
    'topic' = '__MODE__.sentiment.processed',
    'properties.bootstrap.servers' = 'redpanda:9092',
    'format' = 'json',
    'sink.delivery-guarantee' = 'at-least-once'
) LIKE news_input (EXCLUDING OPTIONS);

CREATE TEMPORARY VIEW checked_market AS
SELECT *,
    TRY_CAST(REPLACE(REPLACE(bar_at, 'T', ' '), 'Z', '') AS TIMESTAMP(3)) AS bar_time,
    TRY_CAST(REPLACE(REPLACE(collected_at, 'T', ' '), 'Z', '') AS TIMESTAMP(3)) AS received_time
FROM market_input
WHERE TRIM(symbol) <> ''
    AND asset_type IN ('stock', 'crypto')
    AND TRIM(`source`) <> ''
    AND bar_at LIKE '%Z'
    AND collected_at LIKE '%Z'
    AND low > 0.0
    AND `open` BETWEEN low AND high
    AND `close` BETWEEN low AND high
    AND (volume IS NULL OR volume >= 0.0);

CREATE TEMPORARY VIEW checked_news AS
SELECT *,
    TRY_CAST(REPLACE(REPLACE(published_at, 'T', ' '), 'Z', '') AS TIMESTAMP(3)) AS released_time,
    TRY_CAST(REPLACE(REPLACE(collected_at, 'T', ' '), 'Z', '') AS TIMESTAMP(3)) AS received_time
FROM news_input
WHERE TRIM(article_id) <> ''
    AND `scope` IN ('asset', 'global')
    AND TRIM(scope_key) <> ''
    AND TRIM(title) <> ''
    AND TRIM(url) <> ''
    AND TRIM(publisher) <> ''
    AND TRIM(model) <> ''
    AND collected_at LIKE '%Z'
    AND (published_at IS NULL OR published_at LIKE '%Z')
    AND positive BETWEEN 0.0 AND 1.0
    AND negative BETWEEN 0.0 AND 1.0
    AND neutral BETWEEN 0.0 AND 1.0
    AND ABS(positive + negative + neutral - 1.0) < 0.001;

EXECUTE STATEMENT SET
BEGIN
    INSERT INTO market_output
    SELECT UPPER(TRIM(symbol)), asset_type,
        DATE_FORMAT(bar_time, 'yyyy-MM-dd''T''HH:mm:ss.SSS''Z'''),
        DATE_FORMAT(received_time, 'yyyy-MM-dd''T''HH:mm:ss.SSS''Z'''),
        `open`, high, low, `close`, volume, TRIM(`source`), market_open
    FROM checked_market
    WHERE bar_time IS NOT NULL AND received_time IS NOT NULL;

    INSERT INTO news_output
    SELECT article_id, `scope`, scope_key, TRIM(title), TRIM(url), TRIM(publisher),
        DATE_FORMAT(released_time, 'yyyy-MM-dd''T''HH:mm:ss.SSS''Z'''),
        DATE_FORMAT(received_time, 'yyyy-MM-dd''T''HH:mm:ss.SSS''Z'''),
        positive, negative, neutral, model,
        positive - negative,
        CASE
            WHEN positive > negative AND positive > neutral THEN 'positive'
            WHEN negative > positive AND negative > neutral THEN 'negative'
            ELSE 'neutral'
        END
    FROM checked_news
    WHERE received_time IS NOT NULL
        AND (published_at IS NULL OR released_time IS NOT NULL);
END;
