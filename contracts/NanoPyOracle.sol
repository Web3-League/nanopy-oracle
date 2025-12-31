// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * @title NanoPyOracle
 * @dev AI-powered oracle contract for NanoPy Network
 * Stores data from off-chain ML models and price feeds
 */
contract NanoPyOracle {
    // ============ Structs ============

    struct OracleData {
        int256 value;           // The data value (e.g., sentiment: -1/0/1, price: wei)
        uint256 confidence;     // Confidence 0-1000 (0.0-100.0%)
        uint256 timestamp;      // When the data was recorded
        address provider;       // Who submitted the data
    }

    // ============ State ============

    address public owner;
    mapping(address => bool) public authorizedOracles;
    mapping(bytes32 => OracleData) public data;
    mapping(bytes32 => OracleData[]) public dataHistory;

    uint256 public constant MAX_HISTORY = 100;

    // ============ Events ============

    event OracleUpdated(
        bytes32 indexed key,
        int256 value,
        uint256 confidence,
        uint256 timestamp,
        address indexed provider
    );

    event OracleAuthorized(address indexed oracle, bool authorized);

    // ============ Modifiers ============

    modifier onlyOwner() {
        require(msg.sender == owner, "Not owner");
        _;
    }

    modifier onlyAuthorized() {
        require(authorizedOracles[msg.sender], "Not authorized oracle");
        _;
    }

    // ============ Constructor ============

    constructor() {
        owner = msg.sender;
        authorizedOracles[msg.sender] = true;
    }

    // ============ Admin Functions ============

    function authorizeOracle(address oracle, bool authorized) external onlyOwner {
        authorizedOracles[oracle] = authorized;
        emit OracleAuthorized(oracle, authorized);
    }

    function transferOwnership(address newOwner) external onlyOwner {
        require(newOwner != address(0), "Invalid address");
        owner = newOwner;
    }

    // ============ Oracle Functions ============

    /**
     * @dev Submit oracle data
     * @param key The data key (e.g., keccak256("sentiment:twitter"))
     * @param value The data value
     * @param confidence Confidence level 0-1000
     */
    function submitData(
        bytes32 key,
        int256 value,
        uint256 confidence
    ) external onlyAuthorized {
        require(confidence <= 1000, "Confidence must be <= 1000");

        OracleData memory newData = OracleData({
            value: value,
            confidence: confidence,
            timestamp: block.timestamp,
            provider: msg.sender
        });

        data[key] = newData;

        // Add to history
        if (dataHistory[key].length >= MAX_HISTORY) {
            // Shift history (remove oldest)
            for (uint i = 0; i < MAX_HISTORY - 1; i++) {
                dataHistory[key][i] = dataHistory[key][i + 1];
            }
            dataHistory[key][MAX_HISTORY - 1] = newData;
        } else {
            dataHistory[key].push(newData);
        }

        emit OracleUpdated(key, value, confidence, block.timestamp, msg.sender);
    }

    /**
     * @dev Submit data with string key (convenience function)
     */
    function submitDataString(
        string calldata keyStr,
        int256 value,
        uint256 confidence
    ) external onlyAuthorized {
        bytes32 key = keccak256(bytes(keyStr));

        OracleData memory newData = OracleData({
            value: value,
            confidence: confidence,
            timestamp: block.timestamp,
            provider: msg.sender
        });

        data[key] = newData;
        dataHistory[key].push(newData);

        emit OracleUpdated(key, value, confidence, block.timestamp, msg.sender);
    }

    // ============ Read Functions ============

    /**
     * @dev Get latest data for a key
     */
    function getData(bytes32 key) external view returns (
        int256 value,
        uint256 confidence,
        uint256 timestamp,
        address provider
    ) {
        OracleData storage d = data[key];
        return (d.value, d.confidence, d.timestamp, d.provider);
    }

    /**
     * @dev Get data using string key
     */
    function getDataString(string calldata keyStr) external view returns (
        int256 value,
        uint256 confidence,
        uint256 timestamp,
        address provider
    ) {
        bytes32 key = keccak256(bytes(keyStr));
        OracleData storage d = data[key];
        return (d.value, d.confidence, d.timestamp, d.provider);
    }

    /**
     * @dev Get history length for a key
     */
    function getHistoryLength(bytes32 key) external view returns (uint256) {
        return dataHistory[key].length;
    }

    /**
     * @dev Get historical data point
     */
    function getHistoricalData(bytes32 key, uint256 index) external view returns (
        int256 value,
        uint256 confidence,
        uint256 timestamp,
        address provider
    ) {
        require(index < dataHistory[key].length, "Index out of bounds");
        OracleData storage d = dataHistory[key][index];
        return (d.value, d.confidence, d.timestamp, d.provider);
    }

    /**
     * @dev Check if data is fresh (within maxAge seconds)
     */
    function isDataFresh(bytes32 key, uint256 maxAge) external view returns (bool) {
        return block.timestamp - data[key].timestamp <= maxAge;
    }

    /**
     * @dev Get average value from last N data points
     */
    function getAverageValue(bytes32 key, uint256 count) external view returns (int256) {
        uint256 len = dataHistory[key].length;
        if (len == 0) return 0;

        uint256 actualCount = count > len ? len : count;
        int256 sum = 0;

        for (uint256 i = len - actualCount; i < len; i++) {
            sum += dataHistory[key][i].value;
        }

        return sum / int256(actualCount);
    }
}


/**
 * @title SentimentConsumer
 * @dev Example contract that uses sentiment oracle data
 */
contract SentimentConsumer {
    NanoPyOracle public oracle;
    bytes32 public sentimentKey;

    constructor(address _oracle, string memory _key) {
        oracle = NanoPyOracle(_oracle);
        sentimentKey = keccak256(bytes(_key));
    }

    /**
     * @dev Get current market sentiment
     * @return sentiment -1 (bearish), 0 (neutral), 1 (bullish)
     * @return confidence 0-1000
     */
    function getMarketSentiment() external view returns (int256 sentiment, uint256 confidence) {
        (sentiment, confidence, , ) = oracle.getData(sentimentKey);
    }

    /**
     * @dev Check if sentiment is bullish with high confidence
     */
    function isBullish() external view returns (bool) {
        (int256 sentiment, uint256 confidence, , ) = oracle.getData(sentimentKey);
        return sentiment > 0 && confidence >= 700; // 70% confidence
    }

    /**
     * @dev Execute action based on sentiment
     */
    function executeIfBullish() external {
        (int256 sentiment, uint256 confidence, uint256 timestamp, ) = oracle.getData(sentimentKey);

        require(block.timestamp - timestamp <= 1 hours, "Data too old");
        require(sentiment > 0, "Not bullish");
        require(confidence >= 600, "Low confidence");

        // Your logic here...
        // e.g., trigger a buy order, adjust parameters, etc.
    }
}
