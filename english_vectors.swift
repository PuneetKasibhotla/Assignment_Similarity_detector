// Read tokenized passages from stdin and return one local English vector per passage.
import Foundation
import NaturalLanguage

guard let model = NLEmbedding.wordEmbedding(for: .english) else {
    FileHandle.standardError.write(Data("English word vectors are unavailable.".utf8))
    exit(1)
}
let passages = try JSONDecoder().decode([[String]].self, from: FileHandle.standardInput.readDataToEndOfFile())
var cache: [String: [Double]] = [:]
let vectors = passages.map { words -> [Double] in
    var sum = Array(repeating: 0.0, count: model.dimension)
    for word in words {
        let vector = cache[word] ?? model.vector(for: word) ?? []
        cache[word] = vector
        for index in vector.indices { sum[index] += vector[index] }
    }
    return sum
}
FileHandle.standardOutput.write(try JSONEncoder().encode(vectors))
