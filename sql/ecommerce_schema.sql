-- E-Commerce Database Schema for Customer Intelligence Platform

-- Customers Table
CREATE TABLE customers (
    customer_id INT PRIMARY KEY,
    email VARCHAR(255) UNIQUE,
    phone VARCHAR(20),
    first_name VARCHAR(100),
    last_name VARCHAR(100),
    country VARCHAR(100),
    customer_since DATE,
    account_status VARCHAR(50),
    total_orders INT DEFAULT 0,
    total_spent DECIMAL(10, 2) DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);

-- Orders Table
CREATE TABLE orders (
    order_id INT PRIMARY KEY,
    customer_id INT,
    order_date DATE,
    order_value DECIMAL(10, 2),
    order_status VARCHAR(50),
    payment_method VARCHAR(50),
    shipping_address TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

-- Order Items Table
CREATE TABLE order_items (
    order_item_id INT PRIMARY KEY,
    order_id INT,
    product_id INT,
    quantity INT,
    unit_price DECIMAL(10, 2),
    total_price DECIMAL(10, 2),
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

-- Products Table
CREATE TABLE products (
    product_id INT PRIMARY KEY,
    product_name VARCHAR(255),
    category VARCHAR(100),
    price DECIMAL(10, 2),
    stock_quantity INT,
    avg_rating DECIMAL(3, 2),
    total_reviews INT DEFAULT 0
);

-- Customer Reviews Table
CREATE TABLE reviews (
    review_id INT PRIMARY KEY,
    customer_id INT,
    product_id INT,
    order_id INT,
    review_text TEXT,
    rating INT,
    review_date DATE,
    helpful_count INT DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id),
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

-- Customer Segments Table (Output from ML)
CREATE TABLE customer_segments (
    segment_id INT PRIMARY KEY,
    customer_id INT UNIQUE,
    segment_name VARCHAR(100),
    recency INT,
    frequency INT,
    monetary DECIMAL(10, 2),
    clv_forecast DECIMAL(10, 2),
    churn_probability DECIMAL(5, 4),
    engagement_score DECIMAL(5, 4),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

-- Recommendations Table (Output from ML)
CREATE TABLE recommendations (
    recommendation_id INT PRIMARY KEY,
    customer_id INT,
    recommended_product_id INT,
    recommendation_score DECIMAL(5, 4),
    reason VARCHAR(255),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (recommended_product_id) REFERENCES products(product_id)
);

-- Sentiment Analysis Results
CREATE TABLE sentiment_analysis (
    sentiment_id INT PRIMARY KEY,
    review_id INT,
    sentiment VARCHAR(50),
    confidence DECIMAL(5, 4),
    themes VARCHAR(255),
    insight TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (review_id) REFERENCES reviews(review_id)
);

-- Create Indexes for Performance
CREATE INDEX idx_customer_date ON customers(customer_since);
CREATE INDEX idx_order_customer ON orders(customer_id);
CREATE INDEX idx_order_date ON orders(order_date);
CREATE INDEX idx_review_customer ON reviews(customer_id);
CREATE INDEX idx_review_date ON reviews(review_date);
CREATE INDEX idx_segment_customer ON customer_segments(customer_id);
CREATE INDEX idx_recommendation_customer ON recommendations(customer_id);
