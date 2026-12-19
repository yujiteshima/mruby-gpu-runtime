module GPU
  module Scale
    # Convenience wrapper: uploads `values`, dispatches `scale`, and reads the result back.
    def self.scale(values, factor)
      Buffer.from_array(values).scale(factor).to_a
    end
  end
end
